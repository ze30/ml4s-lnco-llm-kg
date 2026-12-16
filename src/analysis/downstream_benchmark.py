"""Head-to-head downstream ML benchmark: Text2AMR2FRED vs local LLM-KG.

Evaluates the upstream Text2AMR2FRED representations against our local LLM-KG (with
and without explicit polarity) on the exact same 38 paired participants
(76 primary interviews, excluding split fragments):

1. Sync vs Async classification using 20-repeat 5-fold participant-grouped nested CV
   L2 Logistic Regression (both raw and within-subject paired-centered).
2. Unsupervised K-Means + PCA clustering at fixed k = 2 (with k in {2,3,4} logged
   for sensitivity), using 200x 80% participant-level subsampling bootstrap ARI,
   K-Means vs GMM ARI, and 2D PCA variance.
3. Paired Sync vs Async contrast comparison (reusing `llm_kg_analysis` and
   `condition_contrast` on the exact same 38 paired participants).

Usage:
  .venv/bin/python -m src.analysis.downstream_benchmark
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
from scipy.stats import fisher_exact
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score, roc_auc_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.analysis.condition_contrast import (
    choose_columns as amr_choose_columns,
    interview_vector as amr_interview_vector,
    load_interview as amr_load_interview,
    paired_contrast as amr_paired_contrast,
)
from src.analysis.llm_kg_analysis import (
    CORE_DOMAINS,
    _extract_features as llm_extract_features,
    _paired_contrast as llm_paired_contrast,
)
from src.analysis.participant_clustering import (
    FEATURES as AMR_COMPACT_FEATURES,
    interview_features as amr_compact_features,
)
from src.config import config, logger
from src.text.opinions import ConceptAffect

RANDOM_STATE = 42
N_CV_REPEATS = 20
C_GRID = [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0]


def _ensure_wordnet() -> None:
    import nltk

    for res in ("corpora/wordnet", "corpora/wordnet.zip"):
        try:
            nltk.data.find(res)
            return
        except LookupError:
            continue
    nltk.download("wordnet", quiet=True)


def _norm_base(name: str) -> str:
    for suf in (".llm-kg.json", ".kg.json", ".ttl"):
        if name.endswith(suf):
            name = name[:-len(suf)]
    return name.split(".")[0]


def _load_aligned_cohort(
    amr_dir: Path, llm_dir: Path, affect: ConceptAffect
) -> tuple[list[dict[str, Any]], list[str]]:
    """Align AMR `.ttl` and LLM `.llm-kg.json` files 1-to-1 per (vm, condition)."""
    amr_by_key = {(p.parent.name, _norm_base(p.name)): p for p in sorted(amr_dir.glob("*/*.ttl"))}
    grouped: dict[tuple[str, str], list[tuple[Path, Path, dict[str, Any]]]] = defaultdict(list)

    for jpath in sorted(llm_dir.glob("*/*.llm-kg.json")):
        vm = jpath.parent.name
        data = json.loads(jpath.read_text(encoding="utf-8"))
        ttl = amr_by_key.get((vm, _norm_base(data.get("filename", jpath.name))))
        cond = data.get("interview_type", "Unknown")
        if ttl is not None and cond in ("Sync", "Async"):
            grouped[(vm, cond)].append((ttl, jpath, data))

    selected, dropped = {}, []
    for key in sorted(grouped):
        cands = sorted(grouped[key], key=lambda x: (len(x[2].get("relations", [])), x[1].name), reverse=True)
        selected[key] = cands[0]
        for _, ep, ed in cands[1:]:
            dropped.append(f"{ep.parent.name}/{ed.get('filename', ep.name)} ({len(ed.get('relations', []))} rels)")

    paired_vms = sorted({vm for vm, _ in selected if (vm, "Sync") in selected and (vm, "Async") in selected})
    records = []
    for vm in paired_vms:
        for cond in ("Sync", "Async"):
            ttl, jpath, raw_llm = selected[(vm, cond)]
            llm_row, _ = llm_extract_features(jpath)
            amr_comp = amr_compact_features(ttl, affect)
            amr_iv = amr_load_interview(ttl, affect)
            if amr_comp is None or amr_iv is None:
                continue

            rels = raw_llm.get("relations", [])
            n_rel = len(rels)
            dom_tot = Counter(r.get("category") for r in rels if r.get("category") in CORE_DOMAINS)
            for d in CORE_DOMAINS:
                llm_row[f"dom_{d}_total_share"] = round(dom_tot[d] / n_rel, 4) if n_rel else 0.0

            records.append({
                "vm": vm, "condition": cond, "order": llm_row["order"],
                "amr_compact": amr_comp, "amr_iv": amr_iv, "llm_row": llm_row,
            })

    counts = Counter(r["vm"] for r in records)
    return [r for r in records if counts[r["vm"]] == 2], dropped


def _center_by_participant(X: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Subtract each participant's unlabeled pair mean (symmetric in the two sessions, zero label leakage)."""
    Xc = X.astype(float).copy()
    for g in np.unique(groups):
        m = groups == g
        raw_mu = np.nanmean(Xc[m], axis=0)
        Xc[m] -= np.where(np.isfinite(raw_mu), raw_mu, 0.0)
    return Xc


def _paired_perm_p(scores: np.ndarray, y: np.ndarray, groups: np.ndarray, n_perm: int = 5000) -> tuple[float, float]:
    diffs = []
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        if len(idx) == 2 and y[idx[0]] != y[idx[1]]:
            pos, neg = (idx[0], idx[1]) if y[idx[0]] == 1 else (idx[1], idx[0])
            diffs.append(float(scores[pos] - scores[neg]))
    d = np.asarray(diffs, dtype=float)
    pair_acc = float(np.mean(d > 0) + 0.5 * np.mean(d == 0))
    rng = np.random.default_rng(RANDOM_STATE)
    perm = (rng.choice([-1.0, 1.0], size=(n_perm, d.size)) * d[None, :]).mean(axis=1)
    p_val = float((np.sum(np.abs(perm) >= abs(d.mean())) + 1) / (n_perm + 1))
    return round(pair_acc, 4), round(p_val, 4)


def _eval_logreg_cv(
    X_builder, y: np.ndarray, groups: np.ndarray, paired_center: bool, n_repeats: int = N_CV_REPEATS
) -> dict[str, Any]:
    uniq_groups = np.unique(groups)
    rep_baccs, rep_aucs, rep_pair_accs, cs = [], [], [], []
    oof_accum = np.zeros(len(y), dtype=float)

    for rep in range(n_repeats):
        rng = np.random.default_rng(RANDOM_STATE + rep)
        outer_folds = np.array_split(rng.permutation(uniq_groups), 5)
        oof = np.zeros(len(y), dtype=float)

        for te_groups in outer_folds:
            te_mask = np.isin(groups, te_groups)
            tr, te = np.where(~te_mask)[0], np.where(te_mask)[0]
            X_tr, X_te = X_builder(tr, te)
            if paired_center:
                X_tr = _center_by_participant(X_tr, groups[tr])
                X_te = _center_by_participant(X_te, groups[te])

            tr_groups = rng.permutation(np.unique(groups[tr]))
            inner_folds = np.array_split(tr_groups, 4)
            best_c, best_auc = 1.0, -1.0
            for c in C_GRID:
                inner_oof = np.zeros(len(tr), dtype=float)
                for va_groups in inner_folds:
                    iva_mask = np.isin(groups[tr], va_groups)
                    itr, iva = np.where(~iva_mask)[0], np.where(iva_mask)[0]
                    pipe = Pipeline([
                        ("imp", SimpleImputer(strategy="median")),
                        ("sc", StandardScaler()),
                        ("clf", LogisticRegression(C=c, max_iter=2000, random_state=RANDOM_STATE)),
                    ])
                    pipe.fit(X_tr[itr], y[tr][itr])
                    inner_oof[iva] = pipe.predict_proba(X_tr[iva])[:, 1]
                auc = float(roc_auc_score(y[tr], inner_oof))
                if auc > best_auc:
                    best_auc, best_c = auc, c

            cs.append(best_c)
            pipe = Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("clf", LogisticRegression(C=best_c, max_iter=2000, random_state=RANDOM_STATE)),
            ])
            pipe.fit(X_tr, y[tr])
            oof[te] = pipe.predict_proba(X_te)[:, 1]

        oof_accum += oof
        rep_baccs.append(float(balanced_accuracy_score(y, (oof >= 0.5).astype(int))))
        rep_aucs.append(float(roc_auc_score(y, oof)))
        pair_acc, _ = _paired_perm_p(oof, y, groups, n_perm=1)
        rep_pair_accs.append(pair_acc)

    mean_oof = oof_accum / n_repeats
    mean_pair_acc, perm_p = _paired_perm_p(mean_oof, y, groups)
    return {
        "n_repeats": n_repeats,
        "oof_balanced_acc": round(float(np.mean(rep_baccs)), 4),
        "oof_balanced_acc_std": round(float(np.std(rep_baccs, ddof=1)), 4),
        "oof_roc_auc": round(float(np.mean(rep_aucs)), 4),
        "oof_roc_auc_std": round(float(np.std(rep_aucs, ddof=1)), 4),
        "within_subject_pair_acc": round(float(np.mean(rep_pair_accs)), 4),
        "within_subject_pair_acc_std": round(float(np.std(rep_pair_accs, ddof=1)), 4),
        "mean_oof_pair_acc": mean_pair_acc,
        "paired_perm_p": perm_p,
        "median_C": float(np.median(cs)),
    }


def _eval_clustering(
    name: str, X: np.ndarray, groups: np.ndarray, conds: list[str], fixed_k: int = 2, B: int = 200
) -> dict[str, Any]:
    X_imp = SimpleImputer(strategy="median").fit_transform(X)
    Xz = StandardScaler().fit_transform(X_imp[:, X_imp.std(axis=0) > 1e-9])
    uniq_groups = np.unique(groups)
    m_groups = max(fixed_k + 1, int(0.8 * len(uniq_groups)))

    by_k: dict[int, dict[str, float]] = {}
    fixed_labels = None
    for k in (2, 3, 4):
        lab = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit_predict(Xz)
        sil = float(silhouette_score(Xz, lab))
        rng = np.random.default_rng(RANDOM_STATE)
        aris = []
        for _ in range(B):
            sub_g = rng.choice(uniq_groups, size=m_groups, replace=False)
            mask = np.isin(groups, sub_g)
            sub_lab = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit_predict(Xz[mask])
            aris.append(float(adjusted_rand_score(lab[mask], sub_lab)))
        by_k[k] = {
            "silhouette": round(sil, 4),
            "vm_bootstrap_ari_mean": round(float(np.mean(aris)), 4),
            "vm_bootstrap_ari_std": round(float(np.std(aris, ddof=1)), 4),
        }
        if k == fixed_k:
            fixed_labels = lab

    gm_lab = GaussianMixture(n_components=fixed_k, covariance_type="full", random_state=RANDOM_STATE).fit_predict(Xz)
    km_gmm = float(adjusted_rand_score(fixed_labels, gm_lab))
    pca_2d = float(PCA(n_components=2, random_state=RANDOM_STATE).fit(Xz).explained_variance_ratio_.sum())

    cond_p = None
    if fixed_k == 2:
        table = [
            [sum(l == c and cond == cond_name for l, cond in zip(fixed_labels, conds)) for cond_name in ("Sync", "Async")]
            for c in (0, 1)
        ]
        cond_p = round(float(fisher_exact(table)[1]), 4)

    return {
        "representation": name,
        "n_features": int(Xz.shape[1]),
        "k": fixed_k,
        "silhouette": by_k[fixed_k]["silhouette"],
        "bootstrap_ari_mean": by_k[fixed_k]["vm_bootstrap_ari_mean"],
        "bootstrap_ari_std": by_k[fixed_k]["vm_bootstrap_ari_std"],
        "kmeans_vs_gmm_ari": round(km_gmm, 4),
        "pca_2d_variance": round(pca_2d, 4),
        "cluster_condition_fisher_p": cond_p,
        "k3_silhouette": by_k[3]["silhouette"],
        "k3_bootstrap_ari_mean": by_k[3]["vm_bootstrap_ari_mean"],
        "k4_silhouette": by_k[4]["silhouette"],
        "k4_bootstrap_ari_mean": by_k[4]["vm_bootstrap_ari_mean"],
    }


def _plot_benchmark(clf_rows: list[dict[str, Any]], clust_rows: list[dict[str, Any]], out_path: Path) -> None:
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6))

    # Left: Sync vs Async 20-repeat participant-grouped nested CV (raw vs within-subject paired-centered).
    reps = list(dict.fromkeys(r["representation"] for r in clf_rows))
    lookup = {(r["representation"], r["task"]): r for r in clf_rows}
    x = np.arange(len(reps))
    w = 0.34
    for offset, task, label, color in (
        (-w / 2, "sync_async_raw", "Raw features (balanced acc.)", "#2b6cb0"),
        (w / 2, "sync_async_paired", "Within-subject paired (pair acc.)", "#2f855a"),
    ):
        vals = [lookup[(rep, task)]["oof_balanced_acc"] if task.endswith("raw")
                else lookup[(rep, task)]["within_subject_pair_acc"] for rep in reps]
        errs = [lookup[(rep, task)]["oof_balanced_acc_std"] if task.endswith("raw")
                else lookup[(rep, task)]["within_subject_pair_acc_std"] for rep in reps]
        bars = ax.bar(x + offset, vals, width=w, yerr=errs, capsize=3, error_kw={"lw": 0.9, "color": "#222"},
                      color=color, alpha=0.88, label=label)
        for b, v, e in zip(bars, vals, errs):
            ax.text(b.get_x() + b.get_width() / 2, v + e + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=8)

    ax.axhline(0.5, color="0.4", ls="--", lw=1.1, label="Chance (0.50)")
    ax.set_xticks(x)
    ax.set_xticklabels(reps, rotation=16, ha="right", fontsize=8.5)
    ax.set_ylim(0.25, 0.85)
    ax.set_ylabel("Out-of-fold accuracy (20× 5-fold GroupKFold)")
    ax.set_title("Sync vs Async Classification\n(L2 Logistic Regression, 20 repeats ± SD)", fontsize=9.5)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.8, loc="upper left")

    # Right: Side-by-side unsupervised clustering at fixed k = 2 with participant-level bootstrap.
    creps = [r["representation"] for r in clust_rows]
    cx = np.arange(len(creps))
    cw = 0.25
    for idx, (key, label, color) in enumerate((
        ("silhouette", "Silhouette (k = 2)", "#2b6cb0"),
        ("bootstrap_ari_mean", "Participant-bootstrap ARI (200×)", "#2f855a"),
        ("kmeans_vs_gmm_ari", "K-Means vs GMM ARI", "#805ad5"),
    )):
        vals = [r[key] for r in clust_rows]
        bars = ax2.bar(cx + (idx - 1) * cw, vals, width=cw, color=color, alpha=0.88, label=label)
        for b, v in zip(bars, vals):
            lbl = f"{0.0 if abs(v) < 0.005 else v:.2f}"
            ax2.text(b.get_x() + b.get_width() / 2, max(v, 0) + 0.018, lbl, ha="center", va="bottom", fontsize=7.8)

    ax2.set_xticks(cx)
    ax2.set_xticklabels(creps, rotation=16, ha="right", fontsize=8.5)
    ax2.set_ylim(0.0, 1.16)
    ax2.set_ylabel("Score")
    ax2.set_title("Unsupervised Clustering Stability\n(identical 76 sessions, fixed k = 2)", fontsize=9.5)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=7.8, loc="upper left")

    fig.suptitle("Downstream ML Comparison: Text2AMR2FRED vs Local LLM-KG (38 Paired Participants)",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def run_benchmark(amr_dir: Path, llm_dir: Path, output_dir: Path) -> dict[str, Any]:
    _ensure_wordnet()
    records, dropped = _load_aligned_cohort(amr_dir, llm_dir, ConceptAffect())
    groups = np.array([r["vm"] for r in records])
    y_cond = np.array([1 if r["condition"] == "Sync" else 0 for r in records])

    X_amr_comp = np.array([[float(r["amr_compact"][f]) for f in AMR_COMPACT_FEATURES] for r in records])
    # Strictly dimension-matched polarity ablations: 9 vs 9 for classification, 8 vs 8 for clustering.
    nopol_cols = [f"dom_{d}_total_share" for d in CORE_DOMAINS] + ["hypothetical_rate", "qualifier_rate", "non_star_rate"]
    pol_cols = [f"dom_{d}_net_balance" for d in CORE_DOMAINS] + ["hypothetical_rate", "qualifier_rate", "non_star_rate"]
    clust_nopol_cols = [f"dom_{d}_total_share" for d in CORE_DOMAINS] + ["hypothetical_rate", "non_star_rate"]
    clust_pol_cols = [f"dom_{d}_net_balance" for d in CORE_DOMAINS] + ["negation_rate", "non_star_rate"]

    X_nopol = np.array([[float(r["llm_row"][f]) for f in nopol_cols] for r in records])
    X_pol = np.array([[float(r["llm_row"][f]) for f in pol_cols] for r in records])
    amr_ivs = [r["amr_iv"] for r in records]

    def _amr_full_builder(tr, te):
        cols = amr_choose_columns([amr_ivs[i] for i in tr], min_present=max(6, len(tr) // 5))
        return (
            np.array([[amr_interview_vector(amr_ivs[i], cols)[c] for c in cols] for i in tr], dtype=float),
            np.array([[amr_interview_vector(amr_ivs[i], cols)[c] for c in cols] for i in te], dtype=float),
        )

    clf_rows = []
    for name, builder in (
        ("AMR-Compact (6)", lambda tr, te: (X_amr_comp[tr], X_amr_comp[te])),
        ("AMR-Full (CV-cols)", _amr_full_builder),
        ("LLM-NoPol (9)", lambda tr, te: (X_nopol[tr], X_nopol[te])),
        ("LLM-Polarity (9)", lambda tr, te: (X_pol[tr], X_pol[te])),
    ):
        for task, centered in (("sync_async_raw", False), ("sync_async_paired", True)):
            clf_rows.append({"representation": name, "task": task, **_eval_logreg_cv(builder, y_cond, groups, centered)})

    # Clustering stability on the identical 76 interviews at fixed k = 2 (with k = 3, 4 logged).
    all_amr_cols = amr_choose_columns(amr_ivs, min_present=max(8, len(amr_ivs) // 5))
    X_amr_full = np.array([[amr_interview_vector(iv, all_amr_cols)[c] for c in all_amr_cols] for iv in amr_ivs])
    conds = [r["condition"] for r in records]
    clust_rows = [
        _eval_clustering("AMR-Compact (6)", X_amr_comp, groups, conds),
        _eval_clustering(f"AMR-Full ({len(all_amr_cols)})", X_amr_full, groups, conds),
        _eval_clustering("LLM-NoPol (8)", np.array([[float(r["llm_row"][f]) for f in clust_nopol_cols] for r in records]), groups, conds),
        _eval_clustering("LLM-Polarity (8)", np.array([[float(r["llm_row"][f]) for f in clust_pol_cols] for r in records]), groups, conds),
    ]

    # Paired Sync vs Async contrasts reusing existing contrast functions.
    amr_rows = [{"vm": r["vm"], "level": r["condition"], "feats": amr_interview_vector(r["amr_iv"], all_amr_cols)} for r in records]
    amr_res = [x for x in amr_paired_contrast(amr_rows, all_amr_cols, ("Sync", "Async")) if x["testable"]]
    llm_rows = [r["llm_row"] for r in records]
    llm_nopol_res = llm_paired_contrast(llm_rows, "condition", "Sync", "Async", nopol_cols)
    llm_pol_res = llm_paired_contrast(llm_rows, "condition", "Sync", "Async", pol_cols)

    contrasts = [
        {
            "system": "AMR-Full", "n_tested": len(amr_res),
            "n_p05": sum(1 for x in amr_res if (x["wilcoxon_p"] if x["wilcoxon_p"] is not None else x["t_p"]) < 0.05),
            "n_fdr": sum(1 for x in amr_res if x["p_fdr"] is not None and x["p_fdr"] < 0.05),
            "max_abs_dz": round(max(abs(x["dz"]) for x in amr_res), 4),
            "top_feature": f"{amr_res[0]['label']} (dz={amr_res[0]['dz']:+.2f}, p={amr_res[0]['wilcoxon_p']:.3f})",
        },
        {
            "system": "LLM-NoPol", "n_tested": len(llm_nopol_res),
            "n_p05": sum(1 for x in llm_nopol_res if x["wilcoxon_p"] < 0.05),
            "n_fdr": sum(1 for x in llm_nopol_res if x["fdr_significant"]),
            "max_abs_dz": round(max(abs(x["cohen_dz"]) for x in llm_nopol_res), 4),
            "top_feature": f"{llm_nopol_res[0]['feature']} (dz={llm_nopol_res[0]['cohen_dz']:+.2f}, p={llm_nopol_res[0]['wilcoxon_p']:.3f})",
        },
        {
            "system": "LLM-Polarity", "n_tested": len(llm_pol_res),
            "n_p05": sum(1 for x in llm_pol_res if x["wilcoxon_p"] < 0.05),
            "n_fdr": sum(1 for x in llm_pol_res if x["fdr_significant"]),
            "max_abs_dz": round(max(abs(x["cohen_dz"]) for x in llm_pol_res), 4),
            "top_feature": f"{llm_pol_res[0]['feature']} (dz={llm_pol_res[0]['cohen_dz']:+.2f}, p={llm_pol_res[0]['wilcoxon_p']:.3f})",
        },
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(clf_rows, output_dir / "classification_results.csv")
    _write_csv(clust_rows, output_dir / "clustering_comparison.csv")
    _write_csv(contrasts, output_dir / "contrast_comparison.csv")
    _plot_benchmark(clf_rows, clust_rows, output_dir / "downstream_benchmark_comparison.png")

    summary = {
        "n_interviews": len(records), "n_participants": len({r["vm"] for r in records}),
        "dropped_split_fragments": dropped,
        "classification": clf_rows, "clustering": clust_rows, "paired_contrasts": contrasts,
    }
    (output_dir / "downstream_benchmark_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    logger.info(f"Downstream benchmark written to {output_dir}")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Downstream ML comparison: Text2AMR2FRED vs LLM-KG.")
    parser.add_argument("--amr-dir", type=Path, default=None)
    parser.add_argument("--llm-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    processed = Path(config.get("paths.processed_dir", "data/processed"))
    amr_dir = args.amr_dir or (processed / "knowledge_graph")
    llm_dir = args.llm_dir or (processed / "knowledge_graph_llm_canonical")
    out_dir = args.output_dir or (Path(config.get("paths.results_dir", "data/results")) / "downstream_benchmark")
    print(json.dumps(run_benchmark(amr_dir, llm_dir, out_dir), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
