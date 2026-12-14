"""Publication figures (PDF + PNG, sized for a two-column LaTeX paper).

Palette: validated categorical slots 1/2 (Sync = blue #257de0, Async = orange #f47230);
sequential = single blue ramp; diverging = orange <- grey -> blue. Text in neutral inks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

SYNC, ASYNC = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#f4f8fd", "#a9cbf2", "#257de0", "#0d3f7a"])
DIV = LinearSegmentedColormap.from_list("div", [ASYNC, "#f2f2f2", SYNC])

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 8.5, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight", "text.color": INK,
})


def _save(fig, out: Path, name: str) -> list[str]:
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("pdf", "png"):
        p = out / f"{name}.{ext}"
        fig.savefig(p)
        paths.append(str(p))
    plt.close(fig)
    return paths


def _stars(p: float) -> str:
    return "" if not np.isfinite(p) else ("***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "")


def fig_sync_async(e1: pd.DataFrame, out: Path, title_note: str = "") -> list[str]:
    """Left: prevalence Sync vs Async (dumbbell). Right: paired risk difference with 95% CI."""
    order = {"manipulation_check": 0, "confirmatory": 1, "exploratory": 2}
    dropped = int((e1.n_ever == 0).sum())
    d = e1[e1.n_ever > 0].assign(o=e1.family.map(order)).sort_values(["o", "risk_diff"], ascending=[True, True])
    d = d.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(d))[::-1]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 0.24 * len(d) + 1.1), sharey=True,
                                 gridspec_kw={"width_ratios": [1, 1.15], "wspace": 0.06})
    for yi, r in zip(y, d.itertuples()):
        a1.plot([r.prev_async, r.prev_sync], [yi, yi], color=GRID, lw=2, zorder=1)
    a1.scatter(d.prev_sync, y, s=26, color=SYNC, label="Sync", zorder=3, edgecolor="white", linewidth=1)
    a1.scatter(d.prev_async, y, s=26, color=ASYNC, label="Async", zorder=3, edgecolor="white", linewidth=1)
    a1.set_yticks(y)
    a1.set_yticklabels([f"{r.label}" for r in d.itertuples()], fontsize=7.2)
    a1.set_xlim(-0.02, 1.02)
    a1.set_xlabel(f"Participants affirming (share of n = {int(d.n_pairs.iloc[0])})")
    a1.xaxis.grid(True, color=GRID, lw=0.6)
    a1.set_axisbelow(True)
    a1.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=7, handletextpad=0.2)
    a2.axvline(0, color=INK2, lw=0.8)
    for yi, r in zip(y, d.itertuples()):
        col = SYNC if r.risk_diff > 0 else ASYNC if r.risk_diff < 0 else INK2
        a2.plot([r.rd_ci_low, r.rd_ci_high], [yi, yi], color=col, lw=2, solid_capstyle="round")
        a2.scatter([r.risk_diff], [yi], s=22, color=col, zorder=3, edgecolor="white", linewidth=1,
                   marker="D" if r.family != "exploratory" else "o")
        ptxt = "p<0.001" if r.p_primary < 0.001 else f"p={r.p_primary:.3f}"
        a2.text(1.02, yi, f"{r.sync_only}:{r.async_only}  {ptxt}{_stars(r.p_adj)}",
                transform=a2.get_yaxis_transform(), va="center", fontsize=6.4, color=INK2)
    lim = max(0.6, float(np.nanmax(np.abs(d[["rd_ci_low", "rd_ci_high"]].to_numpy()))) + 0.05)
    a2.set_xlim(-lim, lim)
    a2.set_xlabel("Paired risk difference Sync − Async (95% Newcombe CI)")
    a2.xaxis.grid(True, color=GRID, lw=0.6)
    a2.set_axisbelow(True)
    a2.text(1.02, 1.0, "disc. S:A   Mainland–Gart p", transform=a2.transAxes, fontsize=6.4, color=INK2, va="bottom")
    # family separators
    fam = d.family.tolist()
    for i in range(1, len(fam)):
        if fam[i] != fam[i - 1]:
            for ax in (a1, a2):
                ax.axhline((y[i] + y[i - 1]) / 2, color=INK2, lw=0.5, ls=(0, (2, 2)))
    fig.text(0.0, -0.02, "◆ manipulation check / confirmatory (Holm)   ● exploratory (BH-FDR). "
             "Stars: adjusted p. " + (f"{dropped} constructs never reported are omitted. " if dropped else "") + title_note, fontsize=6.3, color=INK2)
    return _save(fig, out, "fig1_sync_async_participant_level")


def fig_polarity(e2: pd.DataFrame, out: Path) -> list[str]:
    d = e2.sort_values("interviews_mentioned").reset_index(drop=True)
    y = np.arange(len(d))
    aff = d.interviews_affirmed.to_numpy()
    neg = d.interviews_negated_only.to_numpy()
    other = (d.interviews_mentioned - d.interviews_affirmed - d.interviews_negated_only).clip(lower=0).to_numpy()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 0.22 * len(d) + 1.0), sharey=True,
                                 gridspec_kw={"width_ratios": [1.3, 1], "wspace": 0.08})
    a1.barh(y, aff, color=SYNC, height=0.7, label="Affirmed (≥1 stated claim)")
    a1.barh(y, neg, left=aff + 0.4, color=ASYNC, height=0.7, label="Only denied")
    a1.barh(y, other, left=aff + neg + 0.8, color="#bdbdbd", height=0.7, label="Only hypothetical")
    a1.set_yticks(y)
    a1.set_yticklabels(d.label, fontsize=7.2)
    a1.set_xlabel("Interviews mentioning the construct (of 76)")
    a1.legend(fontsize=6.6, loc="lower right")
    a1.xaxis.grid(True, color=GRID, lw=0.6)
    a1.set_axisbelow(True)
    a2.barh(y, d.negation_share * 100, color="#8c8c8c", height=0.6)
    for yi, v in zip(y, d.negation_share * 100):
        if np.isfinite(v):
            a2.text(v + 1, yi, f"{v:.0f}%", va="center", fontsize=6.4, color=INK2)
    a2.set_xlabel("Share of construct claims that are denials")
    a2.set_xlim(0, max(60, np.nanmax(d.negation_share * 100) + 10))
    a2.xaxis.grid(True, color=GRID, lw=0.6)
    a2.set_axisbelow(True)
    return _save(fig, out, "fig2_polarity_by_construct")


def fig_attributions(e3: pd.DataFrame, out: Path, min_participants: int = 2) -> list[str]:
    d = e3[e3.participants_explicit_causal >= min_participants]
    if d.empty:
        d = e3.head(10)
    stims = d.groupby("stimulus_label").participants_explicit_causal.sum().sort_values(ascending=False).index.tolist()
    cons = d.groupby("construct_label").participants_explicit_causal.sum().sort_values(ascending=False).index.tolist()
    M = np.zeros((len(stims), len(cons)))
    for r in d.itertuples():
        M[stims.index(r.stimulus_label), cons.index(r.construct_label)] = r.participants_explicit_causal
    fig, ax = plt.subplots(figsize=(0.55 * len(cons) + 2.2, 0.38 * len(stims) + 1.2))
    im = ax.imshow(M, cmap=SEQ, vmin=0, vmax=max(1, M.max()), aspect="auto")
    for i in range(len(stims)):
        for j in range(len(cons)):
            if M[i, j] > 0:
                ax.text(j, i, int(M[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if M[i, j] > 0.55 * M.max() else INK)
    ax.set_xticks(range(len(cons)))
    ax.set_xticklabels(cons, rotation=35, ha="right", fontsize=7)
    ax.set_yticks(range(len(stims)))
    ax.set_yticklabels(stims, fontsize=7)
    ax.spines[:].set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Participants", fontsize=7)
    ax.set_title("Explicit stimulus → experience attributions\n(causal predicates only; participants)", loc="left", fontsize=8)
    return _save(fig, out, "fig3_explicit_attributions")


def fig_cooccurrence(e5: pd.DataFrame, keep: list[str], labels: dict[str, str], out: Path) -> list[str]:
    k = len(keep)
    E = np.full((k, k), np.nan)
    P = np.ones((k, k))
    for r in e5.itertuples():
        i, j = keep.index(r.a), keep.index(r.b)
        E[i, j] = E[j, i] = r.excess
        P[i, j] = P[j, i] = r.p_bh
    lim = np.nanmax(np.abs(E)) if np.isfinite(E).any() else 1
    fig, ax = plt.subplots(figsize=(0.42 * k + 2.0, 0.42 * k + 1.2))
    im = ax.imshow(E, cmap=DIV, vmin=-lim, vmax=lim)
    for i in range(k):
        for j in range(k):
            if i != j and P[i, j] < 0.05:
                ax.text(j, i, "●", ha="center", va="center", fontsize=6, color=INK)
            elif i != j and P[i, j] < 0.20:
                ax.text(j, i, "○", ha="center", va="center", fontsize=6, color=INK)
    ax.set_xticks(range(k))
    ax.set_xticklabels([labels[c] for c in keep], rotation=40, ha="right", fontsize=6.6)
    ax.set_yticks(range(k))
    ax.set_yticklabels([labels[c] for c in keep], fontsize=6.6)
    ax.spines[:].set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("log-OR excess over fixed-margin null", fontsize=7)
    ax.set_title("Participant-level co-reporting (● FDR<.05, ○ FDR<.20)", loc="left")
    return _save(fig, out, "fig4_cooccurrence")


def fig_profiles(e6: dict[str, Any], labels: dict[str, str], out: Path) -> list[str]:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [0.6, 1.4], "wspace": 1.0})
    ks = sorted(int(k) for k in e6["bic"])
    a1.plot(ks, [e6["bic"][k] for k in ks], color=INK2, lw=2, marker="o", ms=5)
    a1.set_xticks(ks)
    a1.set_xlabel("Latent classes K")
    a1.set_ylabel("BIC (lower = better)")
    a1.set_title(f"Model selection\nK=2 vs permuted null: p={e6['p_k2_vs_null']:.3f}", loc="left")
    end = e6["k2"]["endorsement"]
    keys = sorted(end, key=lambda c: end[c][0] - end[c][1])
    y = np.arange(len(keys))
    sz = e6["k2"]["sizes"]
    a2.scatter([end[c][0] for c in keys], y, color=SYNC, s=20, label=f"Class A (n={sz[0]})", zorder=3)
    a2.scatter([end[c][1] for c in keys], y, color="#6a4ce2", s=20, label=f"Class B (n={sz[1]})", zorder=3)
    for yi, c in zip(y, keys):
        a2.plot(end[c], [yi, yi], color=GRID, lw=2, zorder=1)
    a2.set_yticks(y)
    a2.set_yticklabels([labels[c] for c in keys], fontsize=6.6)
    a2.set_xlim(-0.02, 1.02)
    a2.set_xlabel("Endorsement probability")
    a2.legend(fontsize=6.6, loc="lower left", bbox_to_anchor=(0.0, -0.32), ncol=2)
    a2.xaxis.grid(True, color=GRID, lw=0.6)
    a2.set_axisbelow(True)
    a2.set_title(f"K=2 profiles\nbootstrap ARI {e6['k2']['bootstrap_ari_mean']:.2f}", loc="left")
    return _save(fig, out, "fig5_latent_profiles")


def fig_sensitivity(e7: dict[str, Any], out: Path) -> list[str]:
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    bins = np.linspace(0, 1, 21)
    ax.hist(e7["between_distances_sample"], bins=bins, density=True, color="#bdbdbd", label="Between participants")
    ax.hist(e7["within_distances"], bins=bins, density=True, histtype="step", lw=2, color=SYNC,
            label="Within participant (Sync vs Async)")
    ax.axvline(e7["within_median"], color=SYNC, lw=1, ls="--")
    ax.axvline(e7["between_median"], color=INK2, lw=1, ls="--")
    ax.set_xlabel("Jaccard distance between affirmed construct sets")
    ax.set_ylabel("Density")
    ax.legend(fontsize=6.4, loc="upper left")
    ax.set_title(f"Individual consistency (perm. p = {e7['p_within_lt_between']:.3f})", loc="left")
    return _save(fig, out, "fig6_individual_sensitivity")


def fig_period(e8: pd.DataFrame, labels: dict[str, str], out: Path, n: int = 38) -> list[str]:
    """Session-order effect: prevalence after 1st vs 2nd session, plus discordant pairs per sequence."""
    FIRST, SECOND = "#3a3a3a", "#a7adb4"
    d = e8[(e8.prev_first + e8.prev_second) > 0].copy()
    d = d.sort_values("rd_first_minus_second").reset_index(drop=True)
    y = np.arange(len(d))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 0.24 * len(d) + 1.1), sharey=True,
                                 gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.08})
    for i, r in d.iterrows():
        a1.plot([r.prev_first, r.prev_second], [i, i], color=GRID, lw=2.5, zorder=1)
    a1.scatter(d.prev_first, y, s=26, color=FIRST, label="1st session", zorder=3, edgecolor="white", linewidth=1)
    a1.scatter(d.prev_second, y, s=26, color=SECOND, label="2nd session", zorder=3, edgecolor="white", linewidth=1)
    a1.set_yticks(y, [labels.get(k, k) for k in d.construct])
    a1.set_xlim(-0.02, 1.02)
    a1.set_xlabel(f"Participants affirming (share of n = {n})")
    a1.xaxis.grid(True, color=GRID, lw=0.6); a1.set_axisbelow(True)
    a1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handletextpad=0.2)
    for i, r in d.iterrows():
        sig = r.p_bh < 0.05
        a2.plot([r.ci_low, r.ci_high], [i, i], color=FIRST if sig else INK2, lw=2 if sig else 1.2,
                solid_capstyle="round")
        a2.scatter([r.rd_first_minus_second], [i], s=24 if sig else 14, color=FIRST if sig else INK2, zorder=3,
                   edgecolor="white", linewidth=0.8)
        a2.text(1.02, i, f"{int(r.first_only)}:{int(r.second_only)}  q={r.p_bh:.3f}" if r.p_bh >= 0.001 else
                f"{int(r.first_only)}:{int(r.second_only)}  q<0.001", transform=a2.get_yaxis_transform(),
                va="center", fontsize=6.5, color=INK if sig else INK2, fontweight="bold" if sig else "normal")
    a2.text(1.02, len(d) - 0.3, "disc. 1st:2nd  FDR q", transform=a2.get_yaxis_transform(), fontsize=6.5, color=INK2)
    a2.axvline(0, color=INK2, lw=0.8)
    lim = max(0.45, float(np.nanmax(np.abs(d[["ci_low", "ci_high"]].to_numpy()))) + 0.03)
    a2.set_xlim(-lim, lim)
    a2.set_xlabel("Paired difference 1st − 2nd session (95% CI)")
    a2.xaxis.grid(True, color=GRID, lw=0.6); a2.set_axisbelow(True)
    a2.tick_params(axis="y", length=0)
    return _save(fig, out, "fig7_session_order")
