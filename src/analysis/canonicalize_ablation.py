"""Canonicalization ablation across embedding models, thresholds, and antonym guard.

Evaluates raw, surface-only, `all-MiniLM-L6-v2`, and `all-mpnet-base-v2` across
similarity thresholds on the cached raw LLM graphs. Tracks vocabulary reduction,
cross-participant shared entity overlap, duplicate collapse, and over-merge
guardrails (opposite-pole entity collisions and core verb collisions).

Usage:
  .venv/bin/python -m src.analysis.canonicalize_ablation
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import config, logger
from src.text.kg_canonicalize import (
    _get_lemmatizer,
    _merge_relations,
    encode_terms,
    greedy_cluster,
    normalize_entity,
    normalize_negation,
    normalize_predicate,
    terms_are_antonyms,
)

CORE_PREDICATES = [
    "feel", "see", "hear", "think", "believe", "know", "notice", "perceive",
    "expect", "like", "cause", "help", "make", "move", "focus", "lose",
    "control", "remember", "want", "try", "experience", "sense",
]


def _antonym_collisions(entity_map: dict[str, str]) -> list[tuple[str, str, str]]:
    by_target: dict[str, list[str]] = defaultdict(list)
    for term, target in entity_map.items():
        by_target[target].append(term)
    hits = []
    for target, members in sorted(by_target.items()):
        ms = sorted(members)
        for i, a in enumerate(ms):
            for b in ms[i + 1:]:
                if terms_are_antonyms(a, b):
                    hits.append((a, b, target))
    return hits


def _core_pred_collisions(pred_map: dict[str, str]) -> list[tuple[str, str, str]]:
    present = [p for p in CORE_PREDICATES if p in pred_map]
    return [
        (a, b, pred_map[a])
        for i, a in enumerate(present)
        for b in present[i + 1:]
        if pred_map[a] == pred_map[b]
    ]


def _evaluate_raw(loaded: list[tuple[Path, dict[str, Any]]]) -> dict[str, Any]:
    entity_vms: dict[str, set[str]] = defaultdict(set)
    preds: set[str] = set()
    total = multi = 0
    for path, data in loaded:
        vm = path.parent.name
        for rel in data.get("relations", []):
            total += 1
            s, p, o = (rel[k].strip().lower() for k in ("subject", "predicate", "object"))
            if s != "participant":
                entity_vms[s].add(vm)
            if o != "participant":
                entity_vms[o].add(vm)
            preds.add(p)
            segs = {e.get("segment_id") for e in (rel.get("evidence") or []) if e.get("segment_id")}
            if len(segs) >= 2:
                multi += 1
    n_ents = len(entity_vms)
    shared = sum(1 for vms in entity_vms.values() if len(vms) >= 2)
    return {
        "config": "raw", "embed_model": "none", "entity_threshold": None, "predicate_threshold": None,
        "corpus_relations": total, "duplicate_collapse_rate": 0.0,
        "unique_entities": n_ents, "entity_compression": 0.0,
        "shared_entities_ge2_vms": shared, "shared_entity_ratio": round(shared / n_ents, 4) if n_ents else 0.0,
        "unique_predicates": len(preds), "predicate_compression": 0.0,
        "multi_segment_rate": round(multi / total, 4) if total else 0.0,
        "antonym_collisions": 0, "core_pred_collisions": 0,
        "antonym_collision_examples": [], "core_pred_collision_examples": [],
    }


def _evaluate_setting(
    name: str, model_name: str, ent_th: float | None, pred_th: float | None,
    loaded: list[tuple[Path, dict[str, Any]]],
    entity_map: dict[str, str], pred_map: dict[str, str],
    lemmatizer, raw_rels: int, raw_ents: int, raw_preds: int,
) -> dict[str, Any]:
    corpus_can = multi = 0
    entity_vms: dict[str, set[str]] = defaultdict(set)
    preds_used: set[str] = set()
    for path, data in loaded:
        vm = path.parent.name
        merged, stats = _merge_relations(data.get("relations", []), entity_map, pred_map, lemmatizer)
        corpus_can += stats["canonical_relations"]
        for rel in merged:
            if rel["subject"] != "participant":
                entity_vms[rel["subject"]].add(vm)
            if rel["object"] != "participant":
                entity_vms[rel["object"]].add(vm)
            preds_used.add(rel["predicate"])
            segs = {e.get("segment_id") for e in (rel.get("evidence") or []) if e.get("segment_id")}
            if len(segs) >= 2:
                multi += 1

    n_ents = len(entity_vms)
    shared = sum(1 for vms in entity_vms.values() if len(vms) >= 2)
    ant = _antonym_collisions(entity_map)
    pcol = _core_pred_collisions(pred_map)
    return {
        "config": name, "embed_model": model_name, "entity_threshold": ent_th, "predicate_threshold": pred_th,
        "corpus_relations": corpus_can,
        "duplicate_collapse_rate": round(1.0 - corpus_can / raw_rels, 4) if raw_rels else 0.0,
        "unique_entities": n_ents,
        "entity_compression": round(1.0 - n_ents / raw_ents, 4) if raw_ents else 0.0,
        "shared_entities_ge2_vms": shared,
        "shared_entity_ratio": round(shared / n_ents, 4) if n_ents else 0.0,
        "unique_predicates": len(preds_used),
        "predicate_compression": round(1.0 - len(preds_used) / raw_preds, 4) if raw_preds else 0.0,
        "multi_segment_rate": round(multi / corpus_can, 4) if corpus_can else 0.0,
        "antonym_collisions": len(ant),
        "core_pred_collisions": len(pcol),
        "antonym_collision_examples": [f"{a}/{b}->{t}" for a, b, t in ant[:12]],
        "core_pred_collision_examples": [f"{a}/{b}->{t}" for a, b, t in pcol[:12]],
    }


def _plot_ablation(rows: list[dict[str, Any]], out_path: Path) -> None:
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    for cfg, style, lbl in (("raw", ":", "Raw (no cleanup)"), ("surface_only", "--", "Surface + WordNet only")):
        row = next((r for r in rows if r["config"] == cfg), None)
        if row:
            ax.axhline(row["shared_entity_ratio"] * 100, color="0.45", ls=style, lw=1.2, label=lbl)

    styles = {"all-MiniLM-L6-v2": ("#2b6cb0", "o", 7), "all-mpnet-base-v2": ("#c05621", "s", -13)}
    for model_name, (color, marker, y_off) in styles.items():
        sub = sorted(
            [r for r in rows if r["embed_model"] == model_name and r["entity_threshold"] == r["predicate_threshold"]],
            key=lambda r: r["entity_threshold"],
        )
        if not sub:
            continue
        xs = [r["entity_threshold"] for r in sub]
        ys = [r["shared_entity_ratio"] * 100 for r in sub]
        ax.plot(xs, ys, marker=marker, color=color, lw=2.0, label=model_name)
        for x, y, r in zip(xs, ys, sub):
            ax.annotate(str(r["unique_entities"]), (x, y), xytext=(0, y_off),
                        textcoords="offset points", ha="center", fontsize=7.5, color=color)

        ax2.plot(xs, [r["antonym_collisions"] for r in sub], marker=marker, color=color, lw=2.0,
                 label=f"{model_name} (antonyms)")
        ax2.plot(xs, [r["core_pred_collisions"] for r in sub], marker=marker, color=color, lw=1.5, ls="--",
                 alpha=0.7, label=f"{model_name} (core verbs)")

        guarded = next((r for r in rows if r["embed_model"] == model_name and r["config"].endswith("_guarded")), None)
        if guarded:
            ax.scatter([0.78], [guarded["shared_entity_ratio"] * 100], s=100, marker="*", color=color, zorder=5)
            ax2.scatter([0.78], [guarded["antonym_collisions"]], s=105, marker="*", color=color,
                        edgecolors="black", linewidths=0.5, zorder=6, label=f"{model_name} 0.78 + guard")

    ax.set_xlabel("Cosine similarity threshold")
    ax.set_ylabel("Cross-VM shared entity ratio (%)")
    ax.set_title("Vocabulary alignment vs threshold\n(labels = unique entities; * = 0.78/0.80 + guard)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper right")

    ax2.set_xlabel("Cosine similarity threshold")
    ax2.set_ylabel("Over-merge collision count (lower is better)")
    ax2.set_title("Over-merge safety audit\n(opposite-pole entities & core sensory verbs)")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=7.5, loc="upper right")

    fig.suptitle("Canonicalization Ablation on 77 Local-LLM Knowledge Graphs", fontsize=11, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info(f"Saved ablation figure to {out_path}")


def run_ablation(input_dir: Path, output_dir: Path, models: list[str], thresholds: list[float]) -> dict[str, Any]:
    files = sorted(input_dir.glob("*/*.llm-kg.json"))
    if not files:
        raise FileNotFoundError(f"No .llm-kg.json files found under {input_dir}")

    lemmatizer = _get_lemmatizer()
    loaded = [(p, json.loads(p.read_text(encoding="utf-8"))) for p in files]
    all_ents, all_preds = [], []
    for _, data in loaded:
        for rel in data.get("relations", []):
            cp, co, _ = normalize_negation(rel["predicate"], rel["object"], rel.get("polarity", "affirmed"))
            s, o, p = normalize_entity(rel["subject"], lemmatizer), normalize_entity(co, lemmatizer), normalize_predicate(cp, lemmatizer)
            if s != "participant":
                all_ents.append(s)
            if o != "participant":
                all_ents.append(o)
            all_preds.append(p)

    ent_uniques = [t for t, _ in Counter(all_ents).most_common()]
    pred_uniques = [t for t, _ in Counter(all_preds).most_common()]

    raw_row = _evaluate_raw(loaded)
    raw_rels, raw_ents, raw_preds = raw_row["corpus_relations"], raw_row["unique_entities"], raw_row["unique_predicates"]
    rows = [
        raw_row,
        _evaluate_setting(
            "surface_only", "none", None, None, loaded,
            {t: t for t in ent_uniques}, {t: t for t in pred_uniques},
            lemmatizer, raw_rels, raw_ents, raw_preds,
        ),
    ]

    pairs = sorted({(t, t) for t in thresholds} | {(0.78, 0.80)})
    for model_name in models:
        logger.info(f"Encoding {len(ent_uniques)} entities and {len(pred_uniques)} predicates with {model_name}...")
        try:
            ent_embs = encode_terms(ent_uniques, model_name)
            pred_embs = encode_terms(pred_uniques, model_name)
        except Exception as exc:
            logger.warning(f"Skipping embedding model '{model_name}': {exc}")
            continue

        short = "minilm" if "MiniLM" in model_name else ("mpnet" if "mpnet" in model_name else model_name)
        for ent_th, pred_th in pairs:
            pred_map = greedy_cluster(pred_uniques, pred_embs, pred_th, antonym_guard=False)
            ent_map = greedy_cluster(ent_uniques, ent_embs, ent_th, protected={"participant"}, antonym_guard=False)
            tag = f"{short}_{ent_th:.2f}" if ent_th == pred_th else f"{short}_{ent_th:.2f}_{pred_th:.2f}"
            rows.append(_evaluate_setting(tag, model_name, ent_th, pred_th, loaded, ent_map, pred_map, lemmatizer, raw_rels, raw_ents, raw_preds))

            if (ent_th, pred_th) == (0.78, 0.80):
                guarded_map = greedy_cluster(ent_uniques, ent_embs, ent_th, protected={"participant"}, antonym_guard=True)
                rows.append(_evaluate_setting(f"{tag}_guarded", model_name, ent_th, pred_th, loaded, guarded_map, pred_map, lemmatizer, raw_rels, raw_ents, raw_preds))

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_fields = [k for k in rows[0] if not k.endswith("_examples")]
    with open(output_dir / "canonicalize_ablation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        w.writerows({k: r[k] for k in csv_fields} for r in rows)

    summary = {
        "input_dir": str(input_dir),
        "n_interviews": len(loaded),
        "n_participants": len({p.parent.name for p, _ in loaded}),
        "results": rows,
    }
    (output_dir / "canonicalize_ablation.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _plot_ablation(rows, output_dir / "canonicalize_ablation.png")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Canonicalization ablation over embedding models and thresholds.")
    parser.add_argument("--input-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--models", nargs="+", default=["all-MiniLM-L6-v2", "all-mpnet-base-v2"])
    parser.add_argument("--thresholds", nargs="+", type=float, default=[0.70, 0.75, 0.80, 0.85])
    args = parser.parse_args()

    processed = Path(config.get("paths.processed_dir", "data/processed"))
    in_dir = args.input_dir or (processed / "knowledge_graph_llm")
    out_dir = args.output_dir or (Path(config.get("paths.results_dir", "data/results")) / "ablation")
    print(json.dumps(run_ablation(in_dir, out_dir, args.models, args.thresholds), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
