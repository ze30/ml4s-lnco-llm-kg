"""Polarity- and relation-aware downstream analysis for LNCO Meditation OBE LLM KGs.

Exploits attributes unavailable in the upstream Text2AMR2FRED downstream pipeline:
  - Polarity separation (affirmed vs negated experiences, preventing false positives)
  - Modality filtering (stated vs hypothetical)
  - OBE phenomenological domain profiles (bodily_self, vestibular_motion, etc.)
  - Causal / non-star relation shares and cross-participant canonical concepts

Runs the exact experimental contrasts of LNCO Study 4:
  1. Condition (Sync vs Async) — paired Wilcoxon, Cohen's dz, BH-FDR
  2. Order (First vs Second trial) — paired Wilcoxon, Cohen's dz, BH-FDR
  3. Condition x Order crossover (SyncFirst vs AsyncFirst) — Mann-Whitney U on totals, BH-FDR
  4. Interpretable clustering (KMeans + PCA + bootstrap ARI stability)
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
import numpy as np
from scipy.stats import mannwhitneyu, ttest_rel, wilcoxon
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import config, logger
from src.text.llm_knowledge_graph import DOMAIN_CATEGORIES
from src.text.opinions import _load_utterance_sentiment

CORE_DOMAINS = [d for d in DOMAIN_CATEGORIES if d != "other"]
MIN_PAIRS = 6
MIN_GROUP = 4
FDR_ALPHA = 0.05


def _trial_order(filename: str) -> str | None:
    base = filename.split(".")[0]
    parts = base.split("-")
    if len(parts) >= 2 and parts[1].isdigit():
        return {"1": "First", "2": "Second"}.get(parts[1])
    return None


def _bh_fdr(pvals: list[float]) -> list[float]:
    n = len(pvals)
    if n == 0:
        return []
    order = np.argsort(pvals)
    adj = np.empty(n, dtype=float)
    running = 1.0
    for rank_rev, idx in enumerate(order[::-1]):
        rank = n - rank_rev
        p = pvals[idx]
        val = min(running, p * n / rank) if np.isfinite(p) else np.nan
        adj[idx] = val
        if np.isfinite(val):
            running = val
    return [round(float(x), 6) if np.isfinite(x) else np.nan for x in adj]


def _extract_features(json_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    vm = json_path.parent.name
    filename = data.get("filename", json_path.name)
    base = filename[:-4] if filename.lower().endswith(".wav") else filename.split(".")[0]
    participant = data.get("participant", "SPEAKER_01")
    cond = data.get("interview_type", "Unknown")
    order = _trial_order(filename)

    sent_map = _load_utterance_sentiment(vm, base, participant)
    rels = data.get("relations", [])
    n_rel = len(rels)

    aff_by_dom = Counter()
    neg_by_dom = Counter()
    n_aff = n_neg = n_hyp = n_qual = n_non_star = 0
    aff_sentiments = []
    neg_sentiments = []
    concept_records = []

    for r in rels:
        pol = r.get("polarity", "affirmed")
        mod = r.get("modality", "stated")
        dom = r.get("category", "other")
        if dom not in DOMAIN_CATEGORIES:
            dom = "other"

        if pol == "negated":
            n_neg += 1
            neg_by_dom[dom] += 1
        else:
            n_aff += 1
            aff_by_dom[dom] += 1
        if mod == "hypothetical":
            n_hyp += 1
        if r.get("qualifier"):
            n_qual += 1
        if r.get("subject", "").strip().lower() != "participant":
            n_non_star += 1

        ev = r.get("evidence") or []
        seg_sent = None
        if ev and sent_map:
            scores = [sent_map.get(round(float(e["start"]), 2)) for e in ev if "start" in e]
            scores = [s for s in scores if s is not None]
            if scores:
                seg_sent = float(np.mean(scores))
                if pol == "negated":
                    neg_sentiments.append(seg_sent)
                else:
                    aff_sentiments.append(seg_sent)

        obj = r.get("object", "").strip().lower()
        if obj and obj != "participant":
            concept_records.append({
                "vm": vm, "condition": cond, "order": order, "concept": obj,
                "polarity": pol, "modality": mod, "category": dom, "sentiment": seg_sent,
            })

    row: dict[str, Any] = {
        "vm": vm,
        "filename": filename,
        "condition": cond,
        "order": order or "Unknown",
        "n_relations": n_rel,
        "negation_rate": round(n_neg / n_rel, 4) if n_rel else 0.0,
        "hypothetical_rate": round(n_hyp / n_rel, 4) if n_rel else 0.0,
        "qualifier_rate": round(n_qual / n_rel, 4) if n_rel else 0.0,
        "non_star_rate": round(n_non_star / n_rel, 4) if n_rel else 0.0,
        "affirmed_sentiment": round(float(np.mean(aff_sentiments)), 4) if aff_sentiments else np.nan,
        "negated_sentiment": round(float(np.mean(neg_sentiments)), 4) if neg_sentiments else np.nan,
    }
    for dom in CORE_DOMAINS:
        aff = aff_by_dom[dom]
        neg = neg_by_dom[dom]
        row[f"dom_{dom}_aff_share"] = round(aff / n_rel, 4) if n_rel else 0.0
        row[f"dom_{dom}_net_balance"] = round((aff - neg) / n_rel, 4) if n_rel else 0.0
    return row, concept_records


def _paired_contrast(rows: list[dict[str, Any]], factor_key: str, lvl_a: str, lvl_b: str, features: list[str]) -> list[dict[str, Any]]:
    by_vm: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in rows:
        lvl = r.get(factor_key)
        if lvl in (lvl_a, lvl_b):
            # When split recordings exist for the same (vm, level), keep the primary (largest) session.
            prev = by_vm[r["vm"]].get(lvl)
            if prev is None or r.get("n_relations", 0) > prev.get("n_relations", 0):
                by_vm[r["vm"]][lvl] = r

    results = []
    for feat in features:
        xs, ys = [], []
        for vm, pair in sorted(by_vm.items()):
            if lvl_a in pair and lvl_b in pair:
                a, b = pair[lvl_a].get(feat), pair[lvl_b].get(feat)
                if a is not None and b is not None and np.isfinite(a) and np.isfinite(b):
                    xs.append(float(a))
                    ys.append(float(b))
        if len(xs) < MIN_PAIRS:
            continue
        diffs = np.array(xs) - np.array(ys)
        mean_diff = float(np.mean(diffs))
        sd = float(np.std(diffs, ddof=1))
        dz = mean_diff / sd if sd > 1e-12 else 0.0
        t_stat, t_p = ttest_rel(xs, ys) if sd > 1e-12 else (0.0, 1.0)
        if np.allclose(diffs, 0.0):
            w_p = 1.0
        else:
            try:
                _, w_p = wilcoxon(diffs, zero_method="wilcox")
            except ValueError:
                w_p = 1.0
        results.append({
            "feature": feat,
            "n_pairs": len(xs),
            f"mean_{lvl_a}": round(float(np.mean(xs)), 4),
            f"mean_{lvl_b}": round(float(np.mean(ys)), 4),
            "mean_diff": round(mean_diff, 4),
            "cohen_dz": round(dz, 4),
            "t_p": round(float(t_p), 6) if np.isfinite(t_p) else 1.0,
            "wilcoxon_p": round(float(w_p), 6) if np.isfinite(w_p) else 1.0,
            "direction": lvl_a if mean_diff > 0 else (lvl_b if mean_diff < 0 else "tie"),
        })

    if results:
        fdr = _bh_fdr([r["wilcoxon_p"] for r in results])
        for r, q in zip(results, fdr):
            r["p_fdr"] = q
            r["fdr_significant"] = bool(np.isfinite(q) and q < FDR_ALPHA)
        results.sort(key=lambda r: (r["wilcoxon_p"], -abs(r["cohen_dz"])))
    return results


def _crossover_interaction(rows: list[dict[str, Any]], features: list[str]) -> list[dict[str, Any]]:
    by_vm: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in rows:
        if r.get("order") in ("First", "Second"):
            prev = by_vm[r["vm"]].get(r["order"])
            if prev is None or r.get("n_relations", 0) > prev.get("n_relations", 0):
                by_vm[r["vm"]][r["order"]] = r

    results = []
    for feat in features:
        sync_first, async_first = [], []
        for vm, pair in sorted(by_vm.items()):
            if "First" in pair and "Second" in pair:
                v1, v2 = pair["First"].get(feat), pair["Second"].get(feat)
                if v1 is None or v2 is None or not (np.isfinite(v1) and np.isfinite(v2)):
                    continue
                total = float(v1) + float(v2)
                if pair["First"]["condition"] == "Sync":
                    sync_first.append(total)
                elif pair["First"]["condition"] == "Async":
                    async_first.append(total)
        if len(sync_first) < MIN_GROUP or len(async_first) < MIN_GROUP:
            continue
        u_stat, u_p = mannwhitneyu(sync_first, async_first, alternative="two-sided")
        n1, n2 = len(sync_first), len(async_first)
        r_rb = 1.0 - (2.0 * float(u_stat)) / (n1 * n2)
        results.append({
            "feature": feat,
            "n_sync_first": n1,
            "n_async_first": n2,
            "mean_total_sync_first": round(float(np.mean(sync_first)), 4),
            "mean_total_async_first": round(float(np.mean(async_first)), 4),
            "rank_biserial": round(r_rb, 4),
            "mannwhitney_p": round(float(u_p), 6),
        })

    if results:
        fdr = _bh_fdr([r["mannwhitney_p"] for r in results])
        for r, q in zip(results, fdr):
            r["p_fdr"] = q
            r["fdr_significant"] = bool(np.isfinite(q) and q < FDR_ALPHA)
        results.sort(key=lambda r: (r["mannwhitney_p"], -abs(r["rank_biserial"])))
    return results


def _cluster_interviews(rows: list[dict[str, Any]], out_dir: Path) -> dict[str, Any]:
    cluster_feats = [f"dom_{d}_net_balance" for d in CORE_DOMAINS] + ["negation_rate", "non_star_rate"]
    if len(rows) < 6:
        return {"skipped": True, "reason": f"need >= 6 interviews, got {len(rows)}"}

    X = np.array([[float(r.get(f, 0.0) or 0.0) for f in cluster_feats] for r in rows], dtype=float)
    stds = X.std(axis=0)
    keep = stds > 1e-8
    if keep.sum() < 2:
        return {"skipped": True, "reason": "fewer than 2 non-constant features"}
    X_use = StandardScaler().fit_transform(X[:, keep])
    used_names = [f for f, k in zip(cluster_feats, keep) if k]

    k_max = min(4, len(rows) - 1)
    best_k, best_sil, best_labels = 2, -1.0, None
    sil_by_k = {}
    for k in range(2, k_max + 1):
        km = KMeans(n_clusters=k, n_init=20, random_state=42)
        labels = km.fit_predict(X_use)
        sil = float(silhouette_score(X_use, labels))
        sil_by_k[k] = round(sil, 4)
        if sil > best_sil:
            best_sil, best_k, best_labels = sil, k, labels

    # Bootstrap stability (ARI across 30 resamples).
    rng = np.random.default_rng(42)
    aris = []
    n = len(rows)
    for _ in range(30):
        idx = rng.choice(n, size=n, replace=True)
        km_b = KMeans(n_clusters=best_k, n_init=10, random_state=42).fit(X_use[idx])
        pred_all = km_b.predict(X_use)
        aris.append(float(adjusted_rand_score(best_labels, pred_all)))

    pca = PCA(n_components=2, random_state=42).fit(X_use)
    Z = pca.transform(X_use)
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    palette = ["#2b6cb0", "#c05621", "#2f855a", "#805ad5"]
    markers = {"Sync": "o", "Async": "^"}
    for i, r in enumerate(rows):
        c = palette[int(best_labels[i]) % len(palette)]
        m = markers.get(r["condition"], "s")
        ax.scatter(Z[i, 0], Z[i, 1], c=c, marker=m, s=55, alpha=0.85, edgecolors="white", linewidths=0.5)
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    ax.set_title(f"LLM KG Experience Space (k={best_k}, sil={best_sil:.2f}, ARI={np.mean(aris):.2f})")
    handles = [
        plt.Line2D([], [], marker="o", ls="", color=palette[c % len(palette)], markersize=7, label=f"Cluster {c}")
        for c in range(best_k)
    ]
    handles += [
        plt.Line2D([], [], marker=m, ls="", color="0.35", markersize=7, label=cond)
        for cond, m in markers.items()
    ]
    ax.legend(handles=handles, fontsize=8.5, ncol=2, loc="best", frameon=True)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "llm_kg_pca_clusters.png", dpi=150)
    plt.close(fig)

    return {
        "best_k": best_k,
        "silhouette_by_k": sil_by_k,
        "best_silhouette": round(best_sil, 4),
        "bootstrap_ari_mean": round(float(np.mean(aris)), 4),
        "pca_explained_variance": [round(float(v), 4) for v in pca.explained_variance_ratio_],
        "features": used_names,
    }


def _plot_contrasts(cond_res, order_res, out_path: Path):
    panels = [("Condition (Sync - Async)", cond_res), ("Order (First - Second)", order_res)]
    panels = [(t, r) for t, r in panels if r]
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(6.5 * len(panels), 4.4))
    if len(panels) == 1:
        axes = [axes]
    for ax, (title, res) in zip(axes, panels):
        top = res[:10][::-1]
        labels = [r["feature"].replace("dom_", "").replace("_", " ") for r in top]
        dzs = [r["cohen_dz"] for r in top]
        colors = ["#2f855a" if d >= 0 else "#c53030" for d in dzs]
        ax.barh(range(len(top)), dzs, color=colors, alpha=0.85)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_yticks(range(len(top)))
        ax.set_yticklabels(labels, fontsize=8.5)
        ax.set_xlabel("Paired effect size (Cohen's dz)")
        ax.set_title(title, fontsize=10)
        for i, r in enumerate(top):
            star = " *" if r.get("fdr_significant") else ""
            pad = 0.015 if r["cohen_dz"] >= 0 else -0.015
            ax.text(r["cohen_dz"] + pad, i, f"{r['cohen_dz']:+.2f}{star}", va="center",
                    ha="left" if r["cohen_dz"] >= 0 else "right", fontsize=7.8)
        max_abs = max((abs(d) for d in dzs), default=0.5)
        ax.set_xlim(-max_abs * 1.32, max_abs * 1.32)
        ax.grid(axis="x", alpha=0.25)
    fig.suptitle("Polarity-Aware LLM KG Contrasts (* = FDR < 0.05)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _summarize_concepts(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_concept = defaultdict(list)
    for rec in records:
        by_concept[rec["concept"]].append(rec)
    out = []
    for concept, items in by_concept.items():
        vms = {x["vm"] for x in items}
        n_aff = sum(1 for x in items if x["polarity"] != "negated")
        n_neg = sum(1 for x in items if x["polarity"] == "negated")
        sync_aff = sum(1 for x in items if x["condition"] == "Sync" and x["polarity"] != "negated")
        async_aff = sum(1 for x in items if x["condition"] == "Async" and x["polarity"] != "negated")
        sents = [x["sentiment"] for x in items if x["sentiment"] is not None]
        dom = Counter(x["category"] for x in items).most_common(1)[0][0]
        out.append({
            "concept": concept,
            "domain": dom,
            "n_participants": len(vms),
            "n_mentions": len(items),
            "n_affirmed": n_aff,
            "n_negated": n_neg,
            "sync_affirmed": sync_aff,
            "async_affirmed": async_aff,
            "mean_sentiment": round(float(np.mean(sents)), 4) if sents else None,
        })
    out.sort(key=lambda r: (r["n_participants"], r["n_mentions"]), reverse=True)
    return out


def _write_csv(rows: list[dict[str, Any]], path: Path):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def run_analysis(input_dir: Path, output_dir: Path) -> dict[str, Any]:
    files = sorted(input_dir.glob("*/*.llm-kg.json"))
    if not files:
        raise FileNotFoundError(f"No .llm-kg.json files found under {input_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    concept_records = []
    for path in files:
        row, recs = _extract_features(path)
        rows.append(row)
        concept_records.extend(recs)

    test_features = (
        [f"dom_{d}_aff_share" for d in CORE_DOMAINS]
        + [f"dom_{d}_net_balance" for d in CORE_DOMAINS]
        + ["negation_rate", "hypothetical_rate", "qualifier_rate", "non_star_rate", "affirmed_sentiment"]
    )
    cond_res = _paired_contrast(rows, "condition", "Sync", "Async", test_features)
    order_res = _paired_contrast(rows, "order", "First", "Second", test_features)
    inter_res = _crossover_interaction(rows, test_features)
    concepts = _summarize_concepts(concept_records)
    cluster_res = _cluster_interviews(rows, output_dir)

    _write_csv(rows, output_dir / "interview_features.csv")
    _write_csv(cond_res, output_dir / "condition_contrast.csv")
    _write_csv(order_res, output_dir / "order_contrast.csv")
    _write_csv(inter_res, output_dir / "interaction_contrast.csv")
    _write_csv(concepts[:100], output_dir / "top_canonical_concepts.csv")
    _plot_contrasts(cond_res, order_res, output_dir / "llm_kg_contrasts.png")

    summary = {
        "input_dir": str(input_dir),
        "n_interviews": len(rows),
        "n_participants": len({r["vm"] for r in rows}),
        "condition_significant_fdr": [r for r in cond_res if r.get("fdr_significant")],
        "order_significant_fdr": [r for r in order_res if r.get("fdr_significant")],
        "interaction_significant_fdr": [r for r in inter_res if r.get("fdr_significant")],
        "top_condition_contrasts": cond_res[:5],
        "top_order_contrasts": order_res[:5],
        "top_interaction_contrasts": inter_res[:5],
        "clustering": cluster_res,
        "top_concepts": concepts[:15],
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    logger.info(f"LLM KG downstream analysis written to {output_dir}")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Polarity- and relation-aware LNCO analysis on LLM KGs.")
    parser.add_argument("--input-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    processed = Path(config.get("paths.processed_dir", "data/processed"))
    in_dir = args.input_dir or (processed / "knowledge_graph_llm_canonical")
    if not in_dir.exists():
        in_dir = processed / "knowledge_graph_llm"
    out_dir = args.output_dir or (Path(config.get("paths.results_dir", "data/results")) / "llm_kg")
    summary = run_analysis(in_dir, out_dir)
    print(json.dumps({k: v for k, v in summary.items() if k != "top_concepts"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
