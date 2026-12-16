"""Full-cohort diagnostic comparing off-the-shelf KGGen against guarded LLM KGs.

Audits the aligned primary sessions (one Sync and one Async per participant) for:
1. Interviewer bleed, leaked negation strings, and non-participant edge composition
   (interviewer contamination vs clean VR stimulus -> outcome links vs other).
2. Unpolarized KGGen construct mention inflation vs polarity-aware LLM-clean mentions
   across the eight Study-4 OBE constructs from `src.analysis.lnco_insights`.

Writes strictly aggregate JSON, CSV, and PNG outputs (never raw participant quotes).

Usage:
  .venv/bin/python -m src.analysis.kggen_diagnostic
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import re
from statistics import mean
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.analysis.lnco_insights import (
    OBE_CONSTRUCTS,
    _classify_outcome,
    _classify_stimulus,
    load_primary_sessions,
)
from src.config import config, logger

NEG_LEAK_RE = re.compile(
    r"\b(not|no|never|nothing|none|didn't|don't|wasn't|weren't|couldn't|can't|cannot|without|hardly)\b",
    re.I,
)


def _load_primary_kggen(kggen_dir: Path) -> tuple[list[tuple[Path, dict[str, Any]]], list[Path]]:
    """Keep the primary (largest) KGGen recording per (vm, condition) to align 1-to-1 with LLM-clean."""
    files = sorted(kggen_dir.glob("*/*.kggen.json"))
    if not files:
        raise FileNotFoundError(f"No .kggen.json files found under {kggen_dir}")

    grouped: dict[tuple[str, str], list[tuple[Path, dict[str, Any]]]] = defaultdict(list)
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        grouped[(path.parent.name, data.get("interview_type", "Unknown"))].append((path, data))

    primary = []
    for key in sorted(grouped):
        cands = sorted(grouped[key], key=lambda x: (len(x[1].get("relations", [])), x[0].name), reverse=True)
        primary.append(cands[0])
    return primary, files


def _mean_runtime_seconds(files: list[Path]) -> float | None:
    vals = []
    for path in files:
        sec = json.loads(path.read_text(encoding="utf-8")).get("elapsed_seconds")
        if isinstance(sec, (int, float)) and not np.isnan(sec):
            vals.append(float(sec))
    return round(mean(vals), 1) if vals else None


def _audit_sessions(sessions: list[tuple[Path, dict[str, Any]]]) -> dict[str, Any]:
    """Compute interviewer bleed, leaked negations, non-participant breakdown, and OBE construct counts."""
    total_edges = interviewer_edges = leaked_neg = self_loops = 0
    non_part = {"total": 0, "interviewer": 0, "clean_causal": 0, "other": 0}
    c_stats = {
        key: {
            "label": label,
            "vms": set(),
            "aff_vms": set(),
            "neg_vms": set(),
            "total": 0,
            "aff": 0,
            "neg": 0,
        }
        for key, label, _, _ in OBE_CONSTRUCTS
    }

    for path, data in sessions:
        vm = path.parent.name
        for rel in data.get("relations", []):
            total_edges += 1
            subj = (rel.get("subject") or "").strip().lower()
            pred = (rel.get("predicate") or "").strip().lower()
            obj = (rel.get("object") or "").strip().lower()
            pol = (rel.get("polarity") or "affirmed").strip().lower()

            has_interviewer = any(tok in subj or tok in obj for tok in ("interviewer", "experimenter"))
            if has_interviewer:
                interviewer_edges += 1
            if NEG_LEAK_RE.search(f"{pred} {obj}"):
                leaked_neg += 1

            if subj != "participant":
                non_part["total"] += 1
                if subj == obj:
                    self_loops += 1
                if has_interviewer:
                    non_part["interviewer"] += 1
                else:
                    stim = _classify_stimulus(subj)
                    out = _classify_outcome(pred, obj, rel.get("category"))
                    if stim != "other_stimulus" and out != "other_outcome":
                        non_part["clean_causal"] += 1
                    else:
                        non_part["other"] += 1

            text = f"{pred} {obj}".strip()
            for key, _, rx, excl in OBE_CONSTRUCTS:
                if rx.search(text) and not (excl and excl.search(text)):
                    st = c_stats[key]
                    st["vms"].add(vm)
                    st["total"] += 1
                    if pol == "negated":
                        st["neg"] += 1
                        st["neg_vms"].add(vm)
                    else:
                        st["aff"] += 1
                        st["aff_vms"].add(vm)

    np_tot = non_part["total"] or 1
    return {
        "n_sessions": len(sessions),
        "n_participants": len({p.parent.name for p, _ in sessions}),
        "total_edges": total_edges,
        "interviewer_leak_edges": interviewer_edges,
        "interviewer_leak_pct": round(100.0 * interviewer_edges / total_edges, 2) if total_edges else 0.0,
        "leaked_neg_edges": leaked_neg,
        "leaked_neg_pct": round(100.0 * leaked_neg / total_edges, 2) if total_edges else 0.0,
        "non_part_self_loops": self_loops,
        "non_part": {
            **non_part,
            "interviewer_pct": round(100.0 * non_part["interviewer"] / np_tot, 1),
            "clean_causal_pct": round(100.0 * non_part["clean_causal"] / np_tot, 1),
            "other_pct": round(100.0 * non_part["other"] / np_tot, 1),
        },
        "constructs_total": sum(v["total"] for v in c_stats.values()),
        "constructs_aff": sum(v["aff"] for v in c_stats.values()),
        "constructs_neg": sum(v["neg"] for v in c_stats.values()),
        "constructs": {
            key: {
                "label": v["label"],
                "vms": len(v["vms"]),
                "aff_vms": len(v["aff_vms"]),
                "neg_only_vms": len(v["neg_vms"] - v["aff_vms"]),
                "total": v["total"],
                "aff": v["aff"],
                "neg": v["neg"],
            }
            for key, v in c_stats.items()
        },
    }


def _plot_diagnostic(
    kggen: dict[str, Any],
    llm: dict[str, Any],
    kggen_runtime_s: float | None,
    llm_runtime_s: float | None,
    out_path: Path,
) -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": "#333333", "axes.linewidth": 0.8})

    n_vms = llm["n_participants"]
    n_sess = llm["n_sessions"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.5), gridspec_kw={"width_ratios": [1.0, 1.38]})
    fig.suptitle(
        f"KGGen vs Guarded Local LLM Across All {n_vms} Paired Participants ({n_sess} Primary Sessions)",
        fontsize=12.2,
        fontweight="bold",
        y=0.97,
    )

    subtitle_parts = [
        f"All-edge interviewer leak: KGGen {kggen['interviewer_leak_pct']:.1f}% ({kggen['interviewer_leak_edges']:,}) "
        f"vs LLM-clean {llm['interviewer_leak_pct']:.2f}% ({llm['interviewer_leak_edges']:,})",
        f"Leaked negations: {kggen['leaked_neg_pct']:.1f}% vs {llm['leaked_neg_pct']:.1f}%",
    ]
    if kggen_runtime_s and llm_runtime_s:
        pct_slower = round(100.0 * (kggen_runtime_s / llm_runtime_s - 1.0))
        subtitle_parts.append(f"Runtime: {kggen_runtime_s:.0f} s vs {llm_runtime_s:.0f} s/int (+{pct_slower}%)")
    fig.text(0.5, 0.912, "   |   ".join(subtitle_parts), ha="center", va="center", fontsize=8.7, color="#444444")

    # Left panel: non-participant edge composition.
    llm_np, kg_np = llm["non_part"], kggen["non_part"]
    systems = [
        f"LLM-clean\n({llm_np['total']:,} non-part.\n/ {llm['total_edges']:,} total)",
        f"KGGen\n({kg_np['total']:,} non-part.\n/ {kggen['total_edges']:,} total)",
    ]
    interviewer = np.array([llm_np["interviewer_pct"], kg_np["interviewer_pct"]])
    clean_causal = np.array([llm_np["clean_causal_pct"], kg_np["clean_causal_pct"]])
    other = np.array([llm_np["other_pct"], kg_np["other_pct"]])

    y = np.arange(len(systems))
    bar_h = 0.44
    ax1.barh(y, interviewer, height=bar_h, color="#c44e52", label="Interviewer bleed")
    ax1.barh(y, clean_causal, left=interviewer, height=bar_h, color="#4c956c", label="Clean VR stimulus -> outcome")
    ax1.barh(y, other, left=interviewer + clean_causal, height=bar_h, color="#b8c0cc", label="Other non-participant")

    if kg_np["interviewer_pct"] >= 10:
        ax1.text(kg_np["interviewer_pct"] / 2, 1, f"{kg_np['interviewer_pct']:.1f}%\n({kg_np['interviewer']:,})",
                 ha="center", va="center", color="white", fontweight="bold", fontsize=8.8)
    if kg_np["clean_causal_pct"] >= 6:
        ax1.text(kg_np["interviewer_pct"] + kg_np["clean_causal_pct"] / 2, 1, f"{kg_np['clean_causal_pct']:.1f}%",
                 ha="center", va="center", color="white", fontweight="bold", fontsize=8.0)
    if kg_np["other_pct"] >= 10:
        ax1.text(kg_np["interviewer_pct"] + kg_np["clean_causal_pct"] + kg_np["other_pct"] / 2, 1,
                 f"{kg_np['other_pct']:.1f}%\n({kg_np['other']:,})",
                 ha="center", va="center", color="#222222", fontsize=8.8)

    if llm_np["clean_causal_pct"] >= 10:
        ax1.text(llm_np["interviewer_pct"] + llm_np["clean_causal_pct"] / 2, 0,
                 f"{llm_np['clean_causal_pct']:.1f}%\n({llm_np['clean_causal']:,})",
                 ha="center", va="center", color="white", fontweight="bold", fontsize=8.8)
    if llm_np["other_pct"] >= 10:
        ax1.text(llm_np["interviewer_pct"] + llm_np["clean_causal_pct"] + llm_np["other_pct"] / 2, 0,
                 f"{llm_np['other_pct']:.1f}%\n({llm_np['other']:,})",
                 ha="center", va="center", color="#222222", fontsize=8.8)

    ax1.set_yticks(y)
    ax1.set_yticklabels(systems, fontsize=9)
    ax1.set_ylim(-0.55, 1.55)
    ax1.set_xlim(0, 100)
    ax1.set_xlabel("Share of non-participant edges (%)")
    ax1.set_title(
        f"Non-Participant Edge Composition ({n_vms} VMs)\n"
        f"({kg_np['interviewer_pct']:.1f}% of KGGen non-participant edges are interviewer bleed)",
        fontsize=9.8,
        pad=8,
    )
    ax1.grid(axis="x", linestyle=":", alpha=0.5)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=True, fontsize=8.4)

    # Right panel: OBE construct mention counts sorted by KGGen total.
    ordered = sorted(
        [(kggen["constructs"][k]["label"], kggen["constructs"][k]["total"],
          llm["constructs"][k]["aff"], llm["constructs"][k]["neg"])
         for k, _, _, _ in OBE_CONSTRUCTS],
        key=lambda row: row[1],
    )
    labels = [r[0] for r in ordered]
    kg_vals = np.array([r[1] for r in ordered])
    llm_aff = np.array([r[2] for r in ordered])
    llm_neg = np.array([r[3] for r in ordered])

    y2 = np.arange(len(labels))
    h2 = 0.36
    ax2.barh(y2 + h2 / 2, kg_vals, height=h2, color="#dd8452", label=f"KGGen unpolarized ({kggen['constructs_total']:,})")
    ax2.barh(y2 - h2 / 2, llm_aff, height=h2, color="#4c72b0", label=f"LLM-clean affirmed ({llm['constructs_aff']:,})")
    ax2.barh(y2 - h2 / 2, llm_neg, left=llm_aff, height=h2, color="#c44e52", label=f"LLM-clean negated ({llm['constructs_neg']:,})")

    xmax = max(int(kg_vals.max()), int((llm_aff + llm_neg).max()), 1)
    pad = max(8, xmax * 0.015)
    for i in range(len(labels)):
        ax2.text(kg_vals[i] + pad, y2[i] + h2 / 2, f"{kg_vals[i]}",
                 va="center", ha="left", fontsize=8.3, color="#8c4a20", fontweight="bold")
        ax2.text(llm_aff[i] + llm_neg[i] + pad, y2[i] - h2 / 2, f"{llm_aff[i]} (+{llm_neg[i]} neg)",
                 va="center", ha="left", fontsize=8.1, color="#26416b")

    ax2.set_yticks(y2)
    ax2.set_yticklabels(labels, fontsize=9)
    ax2.set_xlim(0, xmax * 1.18)
    ax2.set_xlabel(f"Matched construct mentions across all {n_vms} paired participants ({n_sess} sessions)")
    ax2.set_title("OBE Construct Mentions: Unpolarized KGGen vs Polarity-Aware LLM", fontsize=10.0, pad=8)
    ax2.grid(axis="x", linestyle=":", alpha=0.5)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.18), ncol=3, frameon=True, fontsize=8.2)

    fig.subplots_adjust(left=0.10, right=0.97, top=0.79, bottom=0.22, wspace=0.45)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def run_diagnostic(kggen_dir: Path, llm_dir: Path, output_dir: Path) -> dict[str, Any]:
    kg_primary, kg_all_files = _load_primary_kggen(kggen_dir)
    llm_primary, _ = load_primary_sessions(llm_dir)
    llm_all_files = sorted(llm_dir.glob("*/*.llm-kg.json"))

    kggen_audit = _audit_sessions(kg_primary)
    llm_audit = _audit_sessions(llm_primary)
    kg_rt = _mean_runtime_seconds(kg_all_files)
    llm_rt = _mean_runtime_seconds(llm_all_files)

    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for key, label, _, _ in OBE_CONSTRUCTS:
        kg_c = kggen_audit["constructs"][key]
        ll_c = llm_audit["constructs"][key]
        rows.append({
            "construct": key,
            "label": label,
            "kggen_mentions": kg_c["total"],
            "kggen_vms": kg_c["vms"],
            "llm_affirmed_mentions": ll_c["aff"],
            "llm_negated_mentions": ll_c["neg"],
            "llm_affirmed_vms": ll_c["aff_vms"],
            "llm_negated_only_vms": ll_c["neg_only_vms"],
            "mention_inflation_ratio": round(kg_c["total"] / ll_c["aff"], 2) if ll_c["aff"] else None,
        })
    with open(output_dir / "kggen_construct_comparison.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    _plot_diagnostic(kggen_audit, llm_audit, kg_rt, llm_rt, output_dir / "kggen_quality_and_constructs.png")

    summary = {
        "kggen_dir": str(kggen_dir),
        "llm_dir": str(llm_dir),
        "kggen_mean_runtime_s": kg_rt,
        "llm_mean_runtime_s": llm_rt,
        "kggen": kggen_audit,
        "llm_clean": llm_audit,
    }
    (output_dir / "kggen_diagnostic_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    logger.info(f"KGGen diagnostic written to {output_dir}")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Full-cohort KGGen vs guarded LLM quality and construct diagnostic.")
    parser.add_argument("--kggen-dir", type=Path, default=None)
    parser.add_argument("--llm-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    processed = Path(config.get("paths.processed_dir", "data/processed"))
    kggen_dir = args.kggen_dir or (processed / "knowledge_graph_kggen")
    llm_dir = args.llm_dir or (processed / "knowledge_graph_llm_canonical")
    out_dir = args.output_dir or (Path(config.get("paths.results_dir", "data/results")) / "kggen_diagnostic")
    print(json.dumps(run_diagnostic(kggen_dir, llm_dir, out_dir), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
