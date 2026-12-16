"""Post hoc (16/12/2026): formal test that the session-order drop is larger for anxiety than for
bodily-self components (difference of changes, within participant), and session-to-session stability
of each construct. Reads KGs in memory; writes aggregates only."""
from __future__ import annotations

import itertools
import json

import numpy as np
from scipy import stats as st

from src.science import stats as S
from src.science.addons import KG
from src.science.io import load_interviews, participant_table, write_hypothesis_aggregate
from src.science.neuro import COMPONENTS

FAMILY = ["self_location", "graviceptive", "vestibular_aversive", "low_arousal"]


def by_period(df, members):
    g = df[df.construct.isin(members)].groupby(["vm", "period"]).affirmed.max().unstack()
    return g[1], g[2]


def signflip_p(d: np.ndarray) -> float:
    d = d[d != 0]
    if not len(d):
        return 1.0
    obs = abs(d.sum())
    sums = [abs(np.dot(d, s)) for s in itertools.product((1, -1), repeat=len(d))] if len(d) <= 20 else None
    if sums is None:
        rng = np.random.default_rng(0)
        sums = np.abs((rng.choice((1, -1), size=(200000, len(d))) * d).sum(1))
    return float(np.mean(np.asarray(sums) >= obs - 1e-12))


def main() -> int:
    ivs, _ = load_interviews(KG)
    df = participant_table(ivs)
    a1, a2 = by_period(df, ["anxiety_discomfort"])
    out = {"post_hoc": True, "dissociation": [], "stability": []}
    rows = []
    for comp in FAMILY:
        x1, x2 = by_period(df, COMPONENTS[comp][1])
        d = ((a1 - a2) - (x1.reindex(a1.index) - x2.reindex(a1.index))).to_numpy(float)
        pos, neg = int((d > 0).sum()), int((d < 0).sum())
        boot = np.random.default_rng(1).choice(d, size=(20000, len(d))).mean(1)
        rows.append({"component": comp, "n": int(len(d)), "anx_drop_more": pos, "comp_drop_more": neg,
                     "mean_diff_of_changes": round(float(d.mean()), 3),
                     "ci95": [round(float(np.quantile(boot, .025)), 3), round(float(np.quantile(boot, .975)), 3)],
                     "comp_p1": int(x1.sum()), "comp_p2": int(x2.sum()),
                     "p_signflip": signflip_p(d), "p_sign": float(st.binomtest(pos, pos + neg).pvalue)})
    holm = S.holm([r["p_signflip"] for r in rows])
    for r, q in zip(rows, holm):
        r["p_holm"] = q
    out["dissociation"] = rows

    stab = []
    for c in sorted(df.construct.unique()):
        y1, y2 = by_period(df, [c])
        both, p1, p2 = int(((y1 == 1) & (y2 == 1)).sum()), int(((y1 == 1) & (y2 == 0)).sum()), int(((y1 == 0) & (y2 == 1)).sum())
        nei = len(y1) - both - p1 - p2
        if min(both + p1, both + p2, nei + p1, nei + p2) == 0:
            continue
        orr, p = st.fisher_exact([[both, p1], [p2, nei]])
        stab.append({"construct": c, "both": both, "p1_only": p1, "p2_only": p2, "neither": nei,
                     "or": None if not np.isfinite(orr) else round(float(orr), 2), "p": float(p)})
    for r, q in zip(stab, S.bh([r["p"] for r in stab])):
        r["q_bh"] = q
    out["stability"] = stab
    write_hypothesis_aggregate("dissociation.json", json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
