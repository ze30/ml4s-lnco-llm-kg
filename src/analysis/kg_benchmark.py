"""Intrinsic KG benchmark comparing Text2AMR2FRED, KGGen, and local LLM extractors.

Computes per-interview and per-system structural, grounding, coverage, and runtime
metrics, plus precision metrics from exported `viewer/index.html` human reviews.

Usage:
  .venv/bin/python -m src.analysis.kg_benchmark \
      --system amr:data/processed/knowledge_graph \
      --system kggen:data/processed/knowledge_graph_kggen \
      --system llm_v2:data/processed/knowledge_graph_llm_canonical
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config import config, logger
from src.text.knowledge_graph import FRED_DOMAIN, PROPBANK_MARK
from src.text.kg_canonicalize import _get_lemmatizer, normalize_entity, normalize_predicate

REVIEW_MAP = {
    "supported": "supported",
    "etayee": "supported",
    "étayée": "supported",
    "needs_fix": "needs_fix",
    "to_fix": "needs_fix",
    "a_corriger": "needs_fix",
    "à corriger": "needs_fix",
    "unsupported": "unsupported",
    "non_etayee": "unsupported",
    "non étayée": "unsupported",
}


def _norm_vm(vm: str) -> str:
    vm = vm.strip().upper()
    return f"VM{vm}" if vm.isdigit() else vm


def _interview_key(vm: str, filename: str) -> str:
    stem = filename
    for suffix in (".llm-kg.json", ".kggen.json", ".kg.json", ".ttl"):
        if stem.endswith(suffix):
            stem = stem[:-len(suffix)]
    stem = stem.split(".")[0]  # strip .wav / .WAV / .SPEAKER_01
    return f"{vm.upper()}/{stem}"


def _metrics_from_amr(ttl_path: Path) -> tuple[dict[str, Any], set[str]]:
    from rdflib import Graph

    g = Graph()
    g.parse(str(ttl_path), format="turtle")

    stats_path = ttl_path.parent / f"{ttl_path.stem}.kg.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}

    utts_all = set()
    utts_with_ind = set()
    entities = set()
    verbs = set()
    n_assertions = 0

    for idx, in g.query("""
        PREFIX ia: <http://interview-analysis.local/ontology#>
        SELECT DISTINCT ?idx WHERE { ?u a ia:Utterance ; ia:index ?idx . }
    """):
        utts_all.add(int(idx))

    for idx, cls in g.query("""
        PREFIX ia: <http://interview-analysis.local/ontology#>
        SELECT ?idx ?cls WHERE {
          ?u a ia:Utterance ; ia:index ?idx .
          ?ind ia:fromUtterance ?u ; a ?cls .
        }
    """):
        cs = str(cls)
        utts_with_ind.add(int(idx))
        local = cs.rsplit("/", 1)[-1].rsplit("#", 1)[-1].lower()
        if PROPBANK_MARK in cs:
            verbs.add(local)
            n_assertions += 1
        elif cs.startswith(FRED_DOMAIN):
            entities.add(local)

    n_utt = int(stats.get("n_utterances") or len(utts_all))
    n_ok = int(stats.get("n_utterances_ok") or len(utts_with_ind))
    vm = ttl_path.parent.name
    row = {
        "vm": vm,
        "interview_key": _interview_key(vm, ttl_path.name),
        "n_relations": n_assertions,
        "n_utterances": n_utt,
        "utterance_coverage": round(len(utts_with_ind) / n_utt, 4) if n_utt else np.nan,
        "grounding_rate": round(n_ok / n_utt, 4) if n_utt else np.nan,
        "discarded_relations": int(stats.get("n_utterances_failed", 0)),
        "failed_block_rate": round((n_utt - n_ok) / n_utt, 4) if n_utt else np.nan,
        "negation_rate": np.nan,
        "hypothetical_rate": np.nan,
        "qualifier_rate": np.nan,
        "multi_segment_rate": 0.0,
        "duplicate_edge_rate": np.nan,
        "star_ratio": np.nan,
        "unique_entities": len(entities),
        "unique_predicates": len(verbs),
        "elapsed_seconds": np.nan,
    }
    return row, entities


def _metrics_from_llm_or_kggen(json_path: Path, lemmatizer=None) -> tuple[dict[str, Any], set[str]]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    vm = json_path.parent.name
    rels = data.get("relations", [])
    n_rel = len(rels)

    entities = set()
    predicates = set()
    triples_norm = []
    seg_ids = set()
    n_neg = n_hyp = n_qual = n_multi = n_star = 0

    for rel in rels:
        s = normalize_entity(rel["subject"], lemmatizer)
        p = normalize_predicate(rel["predicate"], lemmatizer)
        o = normalize_entity(rel["object"], lemmatizer)
        if s != "participant":
            entities.add(s)
        if o != "participant":
            entities.add(o)
        predicates.add(p)
        if s == "participant":
            n_star += 1
        pol = rel.get("polarity", "affirmed")
        mod = rel.get("modality", "stated")
        triples_norm.append((s, p, o, pol, mod))
        if pol == "negated":
            n_neg += 1
        if mod == "hypothetical":
            n_hyp += 1
        if rel.get("qualifier"):
            n_qual += 1
        ev = rel.get("evidence") or []
        ev_segs = {e.get("segment_id") for e in ev if e.get("segment_id")}
        seg_ids.update(ev_segs)
        if len(ev_segs) >= 2:
            n_multi += 1

    # For KGGen batch files, recover covered segment count from `blocs` if `evidence` is absent.
    if not seg_ids and isinstance(data.get("blocs"), list):
        for blk in data["blocs"]:
            if blk.get("relations_kggen"):
                seg_ids.update(blk.get("segments", []))

    n_discarded = int(data.get("discarded_relations", 0))
    n_blocks = int(data.get("blocks") or data.get("nombre_blocs") or 0)
    n_failed_blocks = int(data.get("failed_blocks", 0))
    n_utt = int(data.get("n_participant_segments") or 0)
    has_polarity = any("polarity" in r for r in rels)

    n_unique_triples = len(set(triples_norm))
    dup_rate = round(1.0 - (n_unique_triples / n_rel), 4) if n_rel else 0.0
    if data.get("canonicalized") and isinstance(data.get("canonicalization_stats"), dict):
        # Canonicalized graphs are already deduplicated.
        dup_rate = 0.0

    n_raw_kept = int((data.get("canonicalization_stats") or {}).get("raw_relations", n_rel))
    row = {
        "vm": vm,
        "interview_key": _interview_key(vm, data.get("filename", json_path.name)),
        "n_relations": n_rel,
        "n_utterances": n_utt if n_utt else np.nan,
        "utterance_coverage": round(len(seg_ids) / n_utt, 4) if n_utt else np.nan,
        "grounding_rate": (
            round(n_raw_kept / (n_raw_kept + n_discarded), 4)
            if (n_raw_kept + n_discarded) > 0 and "discarded_relations" in data else np.nan
        ),
        "discarded_relations": n_discarded if "discarded_relations" in data else np.nan,
        "failed_block_rate": round(n_failed_blocks / n_blocks, 4) if n_blocks else np.nan,
        "negation_rate": round(n_neg / n_rel, 4) if (n_rel and has_polarity) else np.nan,
        "hypothetical_rate": round(n_hyp / n_rel, 4) if (n_rel and has_polarity) else np.nan,
        "qualifier_rate": round(n_qual / n_rel, 4) if (n_rel and has_polarity) else np.nan,
        "multi_segment_rate": round(n_multi / n_rel, 4) if (n_rel and seg_ids) else np.nan,
        "duplicate_edge_rate": dup_rate,
        "star_ratio": round(n_star / n_rel, 4) if n_rel else np.nan,
        "unique_entities": len(entities),
        "unique_predicates": len(predicates),
        "elapsed_seconds": data.get("elapsed_seconds", np.nan),
    }
    return row, entities


def evaluate_system(
    name: str,
    root: Path,
    include_vms: set[str] | None = None,
    exclude_vms: set[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    json_files = sorted(list(root.glob("*/*.llm-kg.json")) + list(root.glob("*/*.kggen.json")))
    ttl_files = sorted(root.glob("*/*.ttl"))

    rows = []
    entity_vms: dict[str, set[str]] = defaultdict(set)

    if json_files:
        lemmatizer = _get_lemmatizer()
        for path in json_files:
            vm = _norm_vm(path.parent.name)
            if include_vms and vm not in include_vms:
                continue
            if exclude_vms and vm in exclude_vms:
                continue
            row, ents = _metrics_from_llm_or_kggen(path, lemmatizer=lemmatizer)
            row["system"] = name
            rows.append(row)
            for e in ents:
                entity_vms[e].add(vm)
    elif ttl_files:
        for path in ttl_files:
            vm = _norm_vm(path.parent.name)
            if include_vms and vm not in include_vms:
                continue
            if exclude_vms and vm in exclude_vms:
                continue
            row, ents = _metrics_from_amr(path)
            row["system"] = name
            rows.append(row)
            for e in ents:
                entity_vms[e].add(vm)
    else:
        logger.warning(f"System '{name}': no KG files found in {root}")
        return [], {"system": name, "n_interviews": 0}

    numeric_cols = [
        "n_relations", "utterance_coverage", "grounding_rate", "failed_block_rate",
        "negation_rate", "hypothetical_rate", "qualifier_rate", "multi_segment_rate",
        "duplicate_edge_rate", "star_ratio", "unique_entities", "unique_predicates",
        "elapsed_seconds",
    ]
    summary: dict[str, Any] = {
        "system": name,
        "n_interviews": len(rows),
        "n_participants": len({r["vm"] for r in rows}),
        "total_unique_entities": len(entity_vms),
        "shared_entities_ge2_vms": sum(1 for vms in entity_vms.values() if len(vms) >= 2),
        "shared_entity_ratio": (
            round(sum(1 for vms in entity_vms.values() if len(vms) >= 2) / len(entity_vms), 4)
            if entity_vms else 0.0
        ),
    }
    for col in numeric_cols:
        vals = [float(r[col]) for r in rows if r[col] is not None and not (isinstance(r[col], float) and np.isnan(r[col]))]
        summary[f"{col}_mean"] = round(mean(vals), 4) if vals else None
        summary[f"{col}_std"] = round(stdev(vals), 4) if len(vals) > 1 else (0.0 if vals else None)
    return rows, summary


def summarize_reviews(reviews_dir: Path) -> dict[str, Any]:
    """Aggregate exported JSON human reviews from `viewer/index.html`."""
    counts = Counter()
    files = sorted(reviews_dir.glob("*.json"))
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        for item in data.get("reviews", []):
            raw = str(item.get("decision", "")).strip().lower()
            mapped = REVIEW_MAP.get(raw, raw)
            counts[mapped] += 1
    total = sum(counts.values())
    supported = counts["supported"]
    needs_fix = counts["needs_fix"]
    unsupported = counts["unsupported"]
    return {
        "n_review_files": len(files),
        "n_reviewed": total,
        "supported": supported,
        "needs_fix": needs_fix,
        "unsupported": unsupported,
        "strict_precision": round(supported / total, 4) if total else None,
        "lenient_precision": round((supported + needs_fix) / total, 4) if total else None,
        "hallucination_rate": round(unsupported / total, 4) if total else None,
    }


def plot_benchmark(summaries: list[dict[str, Any]], out_path: Path):
    valid = [s for s in summaries if s.get("n_interviews", 0) > 0]
    if not valid:
        return
    names = [s["system"] for s in valid]
    multi_vm = any(s.get("n_participants", 0) >= 2 for s in valid)
    panels = [
        ("n_relations_mean", "Relations / interview", "#2b6cb0"),
        ("utterance_coverage_mean", "Utterance coverage", "#2c7a7b"),
        ("grounding_rate_mean", "Grounding rate", "#2f855a"),
        ("star_ratio_mean", "Star ratio (lower = richer)", "#c05621"),
    ]
    if multi_vm:
        panels.append(("shared_entity_ratio", "Cross-VM shared entities", "#6b46c1"))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.4 * len(panels), 3.6))
    for ax, (key, title, color) in zip(axes, panels):
        vals = [s.get(key) if s.get(key) is not None else 0.0 for s in valid]
        bars = ax.bar(range(len(names)), vals, color=color, alpha=0.88)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=22, ha="right", fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y", alpha=0.25)
        ymax = max(vals) if vals else 0.0
        if ymax > 0:
            ax.set_ylim(0, ymax * 1.15)
        for bar, s in zip(bars, valid):
            raw_v = s.get(key)
            label = "n/a" if raw_v is None else (f"{raw_v:.2f}" if raw_v <= 1.0 else f"{raw_v:.1f}")
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + ymax * 0.015, label,
                    ha="center", va="bottom", fontsize=7.5)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.suptitle("Intrinsic KG Benchmark Across Extractors", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info(f"Saved benchmark plot to {out_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark KG extractors on intrinsic metrics.")
    parser.add_argument(
        "--system", action="append", metavar="NAME:PATH",
        help="Repeatable system spec, e.g. amr:data/processed/knowledge_graph",
    )
    parser.add_argument("--vms", nargs="+", default=None, help="Restrict to these VMs (e.g. dev split)")
    parser.add_argument("--exclude-vms", nargs="+", default=None, help="Exclude these VMs (e.g. held-out test)")
    parser.add_argument("--reviews-dir", type=Path, default=None, help="Directory of exported viewer review JSONs")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    processed = Path(config.get("paths.processed_dir", "data/processed"))
    out_dir = args.output_dir or (Path(config.get("paths.results_dir", "data/results")) / "benchmark")
    out_dir.mkdir(parents=True, exist_ok=True)

    specs: list[tuple[str, Path]] = []
    if args.system:
        for item in args.system:
            if ":" not in item:
                parser.error(f"Expected NAME:PATH for --system, got {item!r}")
            name, path_str = item.split(":", 1)
            specs.append((name.strip(), Path(path_str.strip())))
    else:
        for name, sub in (
            ("Text2AMR2FRED", "knowledge_graph"),
            ("KGGen", "knowledge_graph_kggen"),
            ("LNCO-LLM-raw", "knowledge_graph_llm"),
            ("LNCO-LLM-canon", "knowledge_graph_llm_canonical"),
        ):
            p = processed / sub
            if p.exists():
                specs.append((name, p))

    include_vms = {_norm_vm(v) for v in args.vms} if args.vms else None
    exclude_vms = {_norm_vm(v) for v in args.exclude_vms} if args.exclude_vms else None

    all_rows = []
    summaries = []
    for name, root in specs:
        rows, summary = evaluate_system(name, root, include_vms=include_vms, exclude_vms=exclude_vms)
        all_rows.extend(rows)
        summaries.append(summary)

    if all_rows:
        per_csv = out_dir / "kg_benchmark_per_interview.csv"
        fieldnames = list(all_rows[0].keys())
        with open(per_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(all_rows)

    if summaries:
        sum_csv = out_dir / "kg_benchmark_summary.csv"
        fieldnames = list(summaries[0].keys())
        with open(sum_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(summaries)

    report: dict[str, Any] = {"systems": summaries}
    if args.reviews_dir and args.reviews_dir.exists():
        report["human_reviews"] = summarize_reviews(args.reviews_dir)

    (out_dir / "kg_benchmark_summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    plot_benchmark(summaries, out_dir / "kg_benchmark_comparison.png")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
