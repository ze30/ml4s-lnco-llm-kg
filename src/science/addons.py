"""Post hoc add-ons (16/12/2026): Sync/Async compatible effect sizes and interview-length control
of the session-order anxiety effect. Reads KGs in memory; writes aggregates only."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats as st

from src.science import stats as S
from src.science.io import load_interviews, participant_table, write_hypothesis_aggregate

KG = Path("data/processed/knowledge_graph_llm_canonical")


def main() -> int:
    ivs, info = load_interviews(KG)
    df = participant_table(ivs)
    out: dict = {"post_hoc": True}

    # 1. Sync - Async paired difference per construct with Newcombe CI + minimal detectable split
    rows = []
    for c, g in df.groupby("construct"):
        w = g.pivot(index="vm", columns="condition", values="affirmed").dropna()
        n = len(w)
        a = int(((w.Sync == 1) & (w.Async == 1)).sum()); b = int(((w.Sync == 1) & (w.Async == 0)).sum())
        cc = int(((w.Sync == 0) & (w.Async == 1)).sum()); d = n - a - b - cc
        diff, lo, hi = S.newcombe_paired_diff(a, b, cc, d)
        nd = b + cc
        mde = None
        for k in range(nd + 1):
            if S.mcnemar_exact(k, nd - k) < 0.05:
                mde = abs(2 * k - nd) / n; break
        rows.append({"construct": c, "n": n, "sync_only": b, "async_only": cc, "diff": round(diff, 3),
                     "ci_low": round(lo, 3), "ci_high": round(hi, 3),
                     "max_abs_effect_compatible": round(max(abs(lo), abs(hi)), 3),
                     "min_detectable_with_these_discordants": None if mde is None else round(mde, 3)})
    out["sync_async_compatible_effects"] = rows

    # 2. Interview length vs order, and anxiety effect adjusted for length
    seg = df.drop_duplicates(["vm", "period"]).pivot(index="vm", columns="period", values="n_segments")
    rel = df.drop_duplicates(["vm", "period"]).pivot(index="vm", columns="period", values="n_relations")
    anx = df[df.construct == "anxiety_discomfort"].pivot(index="vm", columns="period", values="affirmed")
    w = seg.add_suffix("_seg").join(rel.add_suffix("_rel")).join(anx).dropna()
    s1, s2, r1, r2 = w["1_seg"], w["2_seg"], w["1_rel"], w["2_rel"]
    out["length_by_period"] = {
        "segments_median_p1": float(s1.median()), "segments_median_p2": float(s2.median()),
        "segments_wilcoxon_p": float(st.wilcoxon(s1, s2).pvalue),
        "relations_median_p1": float(r1.median()), "relations_median_p2": float(r2.median()),
        "relations_wilcoxon_p": float(st.wilcoxon(r1, r2).pvalue)}
    disc = w[w[1] != w[2]]
    dlog = np.log(disc["2_rel"] + 1) - np.log(disc["1_rel"] + 1)
    y = (disc[2] == 1).astype(float).to_numpy()  # 1 = anxiety only in period 2
    X = np.column_stack([np.ones(len(disc)), dlog.to_numpy()])
    res = {"n_discordant": int(len(disc)), "p1_only": int((disc[1] == 1).sum()),
           "p2_only": int((disc[2] == 1).sum()),
           "discordant_with_shorter_p2": int((dlog < 0).sum())}
    try:
        f = S.firth_logit(X, y)
        res.update({"period_logodds_p2_vs_p1_adj_length": float(f["coef"][0]),
                    "period_p_adj_length": float(f["p"][0]), "length_p": float(f["p"][1])})
    except Exception:
        res["fit"] = "unavailable"
    # Concordant comparison: does length drop also in pairs without anxiety change?
    conc = w[w[1] == w[2]]
    res["median_dlog_rel_discordant"] = float(np.median(dlog))
    res["median_dlog_rel_concordant"] = float(np.median(np.log(conc["2_rel"] + 1) - np.log(conc["1_rel"] + 1)))
    out["anxiety_order_adjusted_for_length"] = res

    write_hypothesis_aggregate("addons.json", json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
