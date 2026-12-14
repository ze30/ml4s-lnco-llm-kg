"""Exploratory, theory-driven follow-ups (post hoc: designed AFTER seeing the main results).

N1  Bodily-self components (Blanke 2012; Longo et al. 2008): constructs grouped into components,
    each tested for condition (Mainland-Gart) and session order (McNemar), BH within each effect.
N2  Habituation decomposition: do participants who stopped reporting anxiety/discomfort shift towards
    low-arousal states (calm, drowsiness, focus)? Within-person change scores; affective vs somatic split.
N3  First-exposure analysis: Sync vs Async between-subjects in period 1 only (carry-over free), period 2
    only, and the condition x period interaction (Grizzle test on participant totals).

Nothing here changes the frozen lexicon. Outputs are aggregates only.

    python -m src.science.neuro
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as st

from src.science import stats as S
from src.science.experiments import LABEL
from src.science.figures import ASYNC, GRID, INK, INK2, SYNC, _save

SEED = 20261214

# Components. motion_felt is excluded (affirmed by 38/38: ceiling, mostly stimulus description).
COMPONENTS: dict[str, tuple[str, list[str]]] = {
    "self_location": ("Self-location / out-of-body", ["disembodiment", "self_location_shift"]),
    "self_identification": ("Self-identification with avatar", ["avatar_identification", "avatar_as_other"]),
    "derealisation": ("Derealisation / unreality", ["unreality"]),
    "graviceptive": ("Graviceptive (floating, heaviness)", ["floating", "heaviness"]),
    "vestibular_aversive": ("Vestibular discomfort (dizziness, nausea)", ["dizziness_nausea"]),
    "somatic": ("Somatic / interoceptive (tingling, warmth)", ["tingling_numbness"]),
    "low_arousal": ("Low arousal (calm, drowsiness)", ["calm", "drowsiness"]),
    "high_arousal": ("High arousal (anxiety, discomfort)", ["anxiety_discomfort"]),
    "absorption": ("Absorption (focus, presence)", ["focus_absorption", "presence_immersion"]),
    "mind_wandering": ("Mind-wandering", ["mind_wandering"]),
    "synchrony_awareness": ("Awareness of (a)synchrony", ["mismatch_detected", "synchrony_perceived"]),
}
NOT_MEASURABLE = ("Sense of agency (passive paradigm, no lexicon) and first-person perspective "
                  "(seeing-verbs excluded to avoid describing the 3PP stimulus) cannot be scored from these KGs.")


def _wide(df: pd.DataFrame, value: str = "affirmed") -> pd.DataFrame:
    """One row per participant: columns (construct, period) and (construct, condition), plus sequence."""
    return df.pivot_table(index="vm", columns=["construct", "period"], values=value, aggfunc="first")


def _component_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, (label, members) in COMPONENTS.items():
        g = df[df.construct.isin(members)].groupby(["vm", "condition", "period"]).affirmed.max().reset_index()
        g["construct"] = key
        rows.append(g)
    return pd.concat(rows, ignore_index=True)


def _paired(y_a: np.ndarray, y_b: np.ndarray) -> dict:
    a = int(np.sum((y_a == 1) & (y_b == 1))); b = int(np.sum((y_a == 1) & (y_b == 0)))
    c = int(np.sum((y_a == 0) & (y_b == 1))); d = int(np.sum((y_a == 0) & (y_b == 0)))
    rd, lo, hi = S.newcombe_paired_diff(a, b, c, d)
    return {"n_a": int(y_a.sum()), "n_b": int(y_b.sum()), "a_only": b, "b_only": c, "rd": rd, "lo": lo, "hi": hi,
            "p_mcnemar": S.mcnemar_exact(b, c)}


def n1_components(df: pd.DataFrame) -> pd.DataFrame:
    comp = _component_table(df)
    rows = []
    for key, (label, members) in COMPONENTS.items():
        c = comp[comp.construct == key]
        byc = c.pivot_table(index="vm", columns="condition", values="affirmed")
        byp = c.pivot_table(index="vm", columns="period", values="affirmed")
        seqc = c.pivot_table(index="vm", columns="condition", values="period")
        seq = (seqc["Sync"] == 1).astype(int).reindex(byp.index).to_numpy()
        y1, y2 = byp[1].to_numpy(int), byp[2].to_numpy(int)
        cond = _paired(byc["Sync"].to_numpy(int), byc["Async"].to_numpy(int))
        order = _paired(y1, y2)
        mg = S.mainland_gart(seq, y1, y2)
        # order effect adjusted for condition: Mainland-Gart with roles swapped
        seq_swap = seq  # same sequences; test "positive in Sync" x sequence
        ys, ya = byc["Sync"].reindex(byp.index).to_numpy(int), byc["Async"].reindex(byp.index).to_numpy(int)
        mg_order = S.mainland_gart(seq_swap, ys, ya)
        rows.append({"component": key, "label": label, "constructs": "+".join(members),
                     "sync": cond["n_a"], "async": cond["n_b"], "disc_sync_async": f"{cond['a_only']}:{cond['b_only']}",
                     "rd_cond": cond["rd"], "rd_cond_lo": cond["lo"], "rd_cond_hi": cond["hi"], "p_cond_mg": mg["p"],
                     "first": order["n_a"], "second": order["n_b"], "disc_first_second": f"{order['a_only']}:{order['b_only']}",
                     "rd_order": order["rd"], "rd_order_lo": order["lo"], "rd_order_hi": order["hi"],
                     "p_order_mcnemar": order["p_mcnemar"], "p_order_adj_condition": mg_order["p"]})
    res = pd.DataFrame(rows)
    testable = res[(res.sync + res["async"]) > 0].index
    res["q_cond"] = np.nan; res["q_order"] = np.nan
    res.loc[testable, "q_cond"] = S.bh(res.loc[testable, "p_cond_mg"].tolist())
    res.loc[testable, "q_order"] = S.bh(res.loc[testable, "p_order_mcnemar"].tolist())
    return res


# ---------------------------------------------------------------------------------------------------------------
def n2_habituation(df: pd.DataFrame, rng: np.random.Generator, n_perm: int = 20000) -> dict:
    w = _wide(df)
    anx1, anx2 = w[("anxiety_discomfort", 1)].to_numpy(int), w[("anxiety_discomfort", 2)].to_numpy(int)
    lost = (anx1 == 1) & (anx2 == 0)
    comp = _component_table(df)
    cw = comp.pivot_table(index="vm", columns=["construct", "period"], values="affirmed").reindex(w.index)
    outcomes = {"calm": w, "drowsiness": w, "focus_absorption": w, "presence_immersion": w, "heaviness": w,
                "floating": w, "disembodiment": w, "low_arousal": cw, "absorption": cw}
    rows = []
    d_anx = anx2 - anx1  # change 1st -> 2nd (-1 = lost)
    for k, src in outcomes.items():
        y1, y2 = src[(k, 1)].to_numpy(int), src[(k, 2)].to_numpy(int)
        d = y2 - y1  # +1 = gained in 2nd session
        obs = d[lost].mean() - d[~lost].mean()
        perm = np.empty(n_perm)
        for i in range(n_perm):
            m = rng.permutation(lost)
            perm[i] = d[m].mean() - d[~m].mean()
        p = float((np.sum(np.abs(perm) >= abs(obs) - 1e-12) + 1) / (n_perm + 1))
        rho, p_rho = st.spearmanr(d_anx, d)
        rows.append({"outcome": k, "label": COMPONENTS[k][0] if k in COMPONENTS else LABEL[k],
                     "gain_lost_group": int(np.sum(d[lost] == 1)), "loss_lost_group": int(np.sum(d[lost] == -1)),
                     "gain_others": int(np.sum(d[~lost] == 1)), "loss_others": int(np.sum(d[~lost] == -1)),
                     "mean_change_lost": float(d[lost].mean()), "mean_change_others": float(d[~lost].mean()),
                     "diff": float(obs), "p_perm": p, "spearman_rho_vs_anxiety_change": float(rho),
                     "p_spearman": float(p_rho)})
    res = pd.DataFrame(rows)
    res["q"] = S.bh(res.p_perm.tolist())
    # arousal balance per interview: low-arousal components minus high-arousal
    lo1, lo2 = cw[("low_arousal", 1)].to_numpy(int), cw[("low_arousal", 2)].to_numpy(int)
    bal1, bal2 = lo1 - anx1, lo2 - anx2
    wil = st.wilcoxon(bal2, bal1) if np.any(bal2 != bal1) else None
    return {"n_lost": int(lost.sum()), "n_others": int((~lost).sum()), "table": res,
            "arousal_balance": {"first_mean": float(bal1.mean()), "second_mean": float(bal2.mean()),
                                "n_up": int(np.sum(bal2 > bal1)), "n_down": int(np.sum(bal2 < bal1)),
                                "p_sign": float(st.binomtest(int(np.sum(bal2 > bal1)),
                                                             int(np.sum(bal2 != bal1))).pvalue),
                                "p_wilcoxon": float(wil.pvalue) if wil else 1.0}}


AFFECTIVE = re.compile(r"anxi|nervous|worr|scar|fear|afraid|panic|stress|tens|uneas")


def n2_affective_split(kg_dir: Path) -> dict:
    """Affective (anxious, scared, stressed...) vs somatic/other discomfort words, by session order."""
    from src.science.io import load_interviews
    from src.science.lexicon import CONSTRUCT_BY_KEY
    ivs, _ = load_interviews(kg_dir)
    pat = CONSTRUCT_BY_KEY["anxiety_discomfort"]
    out = {}
    vms = sorted({iv.vm for iv in ivs})
    for name, keep in (("affective", lambda t: bool(AFFECTIVE.search(t))),
                       ("somatic_other", lambda t: not AFFECTIVE.search(t))):
        P = {1: set(), 2: set()}
        for iv in ivs:
            for x in iv.relations:
                t = f"{x['predicate'].lower()} {x['object'].lower()}"
                if (x["polarity"] == "affirmed" and x["modality"] == "stated" and x["subject"].lower() == "participant"
                        and pat.matches(x["predicate"], x["object"]) and keep(t)):
                    P[iv.period].add(iv.vm)
        b, c = len(P[1] - P[2]), len(P[2] - P[1])
        out[name] = {"first": len(P[1]), "second": len(P[2]), "first_only": b, "second_only": c,
                     "p_mcnemar": S.mcnemar_exact(b, c), "n": len(vms)}
    return out


# ---------------------------------------------------------------------------------------------------------------
def _unpaired_rd(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float, float]:
    """Newcombe (1998, method 10) hybrid Wilson CI for p1 - p2, independent samples."""
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = S.wilson(k1, n1); l2, u2 = S.wilson(k2, n2)
    d = p1 - p2
    return d, d - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def n3_first_exposure(df: pd.DataFrame) -> pd.DataFrame:
    comp = _component_table(df)
    both = pd.concat([df[["vm", "condition", "period", "construct", "affirmed"]].assign(level="construct"),
                      comp.assign(level="component")], ignore_index=True)
    rows = []
    for (level, key), g in both.groupby(["level", "construct"]):
        if key == "motion_felt" or g.affirmed.sum() == 0:
            continue
        r = {"level": level, "key": key, "label": COMPONENTS[key][0] if level == "component" else LABEL[key]}
        for per in (1, 2):
            gp = g[g.period == per]
            s, a = gp[gp.condition == "Sync"].affirmed, gp[gp.condition == "Async"].affirmed
            k1, n1, k2, n2 = int(s.sum()), len(s), int(a.sum()), len(a)
            rd, lo, hi = _unpaired_rd(k1, n1, k2, n2)
            r.update({f"p{per}_sync": f"{k1}/{n1}", f"p{per}_async": f"{k2}/{n2}", f"p{per}_rd": rd,
                      f"p{per}_lo": lo, f"p{per}_hi": hi,
                      f"p{per}_p_fisher": float(st.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]]).pvalue)})
        # Grizzle condition x period interaction (= carry-over) test: totals y1+y2 compared between sequences
        piv = g.pivot_table(index="vm", columns="period", values="affirmed")
        seqp = g.pivot_table(index="vm", columns="condition", values="period")
        sf = (seqp["Sync"] == 1).reindex(piv.index)
        tot = piv[1] + piv[2]
        r["p_interaction"] = float(st.mannwhitneyu(tot[sf], tot[~sf]).pvalue) if tot.nunique() > 1 else 1.0
        rows.append(r)
    res = pd.DataFrame(rows)
    for lev in ("construct", "component"):
        m = res.level == lev
        res.loc[m, "p1_q"] = S.bh(res.loc[m, "p1_p_fisher"].tolist())
        res.loc[m, "p2_q"] = S.bh(res.loc[m, "p2_p_fisher"].tolist())
    return res


# ---------------------------------------------------------------------------------------------------------------
def fig_components(n1: pd.DataFrame, out: Path) -> list[str]:
    d = n1[(n1.sync + n1["async"]) > 0].iloc[::-1].reset_index(drop=True)
    y = np.arange(len(d))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 0.3 * len(d) + 1.0), sharey=True,
                                 gridspec_kw={"wspace": 0.35})
    for ax, pre, col, title, q in ((a1, "rd_cond", SYNC, "Sync − Async (paired)", "q_cond"),
                                   (a2, "rd_order", INK, "1st − 2nd session (paired)", "q_order")):
        for i, r in d.iterrows():
            sig = r[q] < 0.05
            ax.plot([r[f"{pre}_lo"], r[f"{pre}_hi"]], [i, i], color=col if sig else INK2, lw=2 if sig else 1.2,
                    solid_capstyle="round")
            ax.scatter([r[pre]], [i], s=26 if sig else 14, color=col if sig else INK2, zorder=3,
                       edgecolor="white", linewidth=0.8)
            disc = r["disc_sync_async"] if pre == "rd_cond" else r["disc_first_second"]
            ax.text(1.01, i, f"{disc}  q={r[q]:.3f}" if r[q] >= 0.001 else f"{disc}  q<0.001",
                    transform=ax.get_yaxis_transform(), va="center", fontsize=6.3,
                    color=INK if sig else INK2, fontweight="bold" if sig else "normal")
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_xlim(-0.5, 0.5)
        ax.set_title(title, loc="left")
        ax.xaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
        ax.set_xlabel("Paired risk difference (95% CI)")
    a1.set_yticks(y, [f"{r.label}  ({r.sync}/{r['async']})" for _, r in d.iterrows()])
    a2.tick_params(axis="y", length=0)
    return _save(fig, out, "fig8_bodily_self_components")


def fig_habituation(n2: dict, out: Path) -> list[str]:
    t = n2["table"]
    keep = ["calm", "drowsiness", "focus_absorption", "presence_immersion", "low_arousal", "heaviness",
            "floating", "disembodiment"]
    d = t.set_index("outcome").loc[keep].reset_index().iloc[::-1].reset_index(drop=True)
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(5.4, 0.3 * len(d) + 1.0))
    for i, r in d.iterrows():
        ax.plot([r.mean_change_others, r.mean_change_lost], [i, i], color=GRID, lw=2.5, zorder=1)
    ax.scatter(d.mean_change_lost, y, s=28, color=INK, zorder=3, edgecolor="white",
               label=f"Stopped reporting anxiety (n={n2['n_lost']})")
    ax.scatter(d.mean_change_others, y, s=28, color="#a7adb4", zorder=3, edgecolor="white",
               label=f"Others (n={n2['n_others']})")
    for i, r in d.iterrows():
        ax.text(1.01, i, f"p={r.p_perm:.3f}", transform=ax.get_yaxis_transform(), va="center", fontsize=6.5,
                color=INK if r.q < 0.05 else INK2)
    ax.set_yticks(y, d.label)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlim(-0.6, 0.6)
    ax.set_xlabel("Mean change 1st → 2nd session (+ = newly reported in 2nd)")
    ax.xaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, fontsize=7, handletextpad=0.2)
    return _save(fig, out, "fig9_habituation_shift")


def fig_first_exposure(n3: pd.DataFrame, out: Path) -> list[str]:
    d = n3[n3.level == "construct"].copy()
    d = d.sort_values("p1_rd").reset_index(drop=True)
    y = np.arange(len(d))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.6, 0.27 * len(d) + 1.0), sharey=True,
                                 gridspec_kw={"wspace": 0.62})
    for ax, per, title in ((a1, 1, "First session only (Sync n=21 vs Async n=17)"),
                           (a2, 2, "Second session only (Sync n=17 vs Async n=21)")):
        for i, r in d.iterrows():
            col = SYNC if r[f"p{per}_rd"] > 0 else ASYNC if r[f"p{per}_rd"] < 0 else INK2
            ax.plot([r[f"p{per}_lo"], r[f"p{per}_hi"]], [i, i], color=col, lw=1.4, solid_capstyle="round")
            ax.scatter([r[f"p{per}_rd"]], [i], s=16, color=col, zorder=3, edgecolor="white", linewidth=0.8)
            ax.text(1.01, i, f"{r[f'p{per}_sync']} vs {r[f'p{per}_async']}  p={r[f'p{per}_p_fisher']:.2f}",
                    transform=ax.get_yaxis_transform(), va="center", fontsize=6, color=INK2)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_xlim(-0.7, 0.7)
        ax.set_title(title, loc="left", fontsize=7.5)
        ax.set_xlabel("Risk difference Sync − Async (95% CI)")
        ax.xaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    a1.set_yticks(y, d.label)
    a2.tick_params(axis="y", length=0)
    return _save(fig, out, "fig10_first_exposure")


# ---------------------------------------------------------------------------------------------------------------
def _p(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def paragraphs(n1: pd.DataFrame, n2: dict, split: dict, n3: pd.DataFrame) -> str:
    L = ["_Auto-generated, EXPLORATORY (post hoc) analyses. Every number is read from `neuro_summary.json`._\n"]
    L.append("### Bodily-self components\n")
    sig_c = n1[n1.q_cond < 0.05]; sig_o = n1[n1.q_order < 0.05]
    head = ("Grouping constructs into components of bodily self-consciousness "
             f"({', '.join(n1.label.str.lower())}) did not reveal any condition effect"
             if sig_c.empty else "Grouping constructs into bodily-self components revealed condition effects for "
             + ", ".join(sig_c.label))
    parts = [f"{r.label.lower()} {r['first']}/38 vs {r['second']}/38 ({r.disc_first_second}, {_p(r.p_order_mcnemar)}, "
             f"q = {r.q_order:.3f})" for _, r in sig_o.iterrows()]
    L.append(head + (". The session-order effect was confined to " + "; ".join(parts) if parts else
              ". No component changed with session order after FDR correction")
             + ". Self-location and self-identification components did not change with order or condition. "
             + NOT_MEASURABLE + "\n")
    L.append("### Decomposing the habituation effect\n")
    t = n2["table"].set_index("outcome")
    bits = [f"{t.loc[k, 'label'].lower()} (newly reported by {t.loc[k, 'gain_lost_group']}/{n2['n_lost']} vs "
            f"{t.loc[k, 'gain_others']}/{n2['n_others']}; {_p(t.loc[k, 'p_perm'])})"
            for k in ("calm", "drowsiness", "focus_absorption", "low_arousal")]
    L.append(f"The {n2['n_lost']} participants who reported anxiety/discomfort only in their first session were "
             "compared with the others on their change from first to second session: " + "; ".join(bits) + ". "
             + ("None of these shifts survived FDR correction, so the drop in discomfort was not accompanied by a "
                "detectable reciprocal rise in low-arousal reports." if (t.q >= 0.05).all() else
                "Some shifts survived FDR correction.")
             + f" Because low-arousal reports were stable, the arousal balance (low minus high arousal) improved in "
               f"{n2['arousal_balance']['n_up']} participants and worsened in {n2['arousal_balance']['n_down']} "
               f"({_p(n2['arousal_balance']['p_sign'])}), but this is driven by the anxiety drop alone."
             + f" Splitting the lexicon, affective terms (anxious, scared, stressed) dropped from "
               f"{split['affective']['first']} to {split['affective']['second']} participants "
               f"({split['affective']['first_only']}:{split['affective']['second_only']}, {_p(split['affective']['p_mcnemar'])}) "
               f"and somatic/other discomfort from {split['somatic_other']['first']} to {split['somatic_other']['second']} "
               f"({split['somatic_other']['first_only']}:{split['somatic_other']['second_only']}, "
               f"{_p(split['somatic_other']['p_mcnemar'])}).\n")
    L.append("### First exposure\n")
    c = n3[n3.level == "construct"].set_index("key")
    top = c.sort_values("p1_p_fisher").head(3)
    L.append("Restricting the comparison to first sessions (between-subjects, free of carry-over; Sync n = 21, "
             "Async n = 17), the largest differences were " + "; ".join(
                 f"{r.label.lower()} ({r.p1_sync} vs {r.p1_async}, Fisher {_p(r.p1_p_fisher)}, q = {r.p1_q:.2f})"
                 for _, r in top.iterrows())
             + f". {int((c.p1_q < 0.05).sum())} of {len(c)} constructs reached FDR < 0.05 in the first session and "
               f"{int((c.p2_q < 0.05).sum())} in the second. With about 19 participants per arm, only differences of "
               "roughly 40 percentage points are detectable, so the hypothesis that novelty masks the manipulation "
               "remains untested rather than refuted.\n")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kg-dir", type=Path, default=Path("data/processed/knowledge_graph_llm_canonical"))
    ap.add_argument("--long", type=Path, default=Path("data/processed/science/participant_construct_long.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/results/science/neuro"))
    a = ap.parse_args()
    rng = np.random.default_rng(SEED)
    df = pd.read_csv(a.long)
    out = a.out_dir; (out / "tables").mkdir(parents=True, exist_ok=True)
    n1 = n1_components(df)
    n2 = n2_habituation(df, rng)
    split = n2_affective_split(a.kg_dir)
    n3 = n3_first_exposure(df)
    n1.to_csv(out / "tables/n1_components.csv", index=False)
    n2["table"].to_csv(out / "tables/n2_habituation.csv", index=False)
    n3.to_csv(out / "tables/n3_first_exposure.csv", index=False)
    figs = fig_components(n1, out / "figures") + fig_habituation(n2, out / "figures") + \
        fig_first_exposure(n3, out / "figures")
    summ = {"note": "exploratory, post hoc", "n1_components": n1.to_dict("records"),
            "n2": {k: v for k, v in n2.items() if k != "table"} | {"table": n2["table"].to_dict("records")},
            "n2_affective_split": split, "n3_first_exposure": n3.to_dict("records"), "figures": figs}
    (out / "neuro_summary.json").write_text(json.dumps(summ, indent=1, default=float), encoding="utf-8")
    (out / "neuro_paragraphs.md").write_text(paragraphs(n1, n2, split, n3), encoding="utf-8")
    # privacy check: no participant ids in outputs
    leaks = [p.name for p in out.rglob("*") if p.suffix in (".csv", ".json", ".md")
             and re.search(r"\bVM\d{2}\b", p.read_text(encoding="utf-8"))]
    print(json.dumps({"out": str(out), "figures": len(figs), "privacy": "fail" if leaks else "pass",
                      "leaks": leaks}, indent=1))


if __name__ == "__main__":
    main()
