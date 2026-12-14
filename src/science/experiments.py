"""The selected Study 4 experiments. Each returns aggregate-only tables (no quotes, no VM ids)."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as st

from src.science import stats as S
from src.science.io import Interview
from src.science.lexicon import CONSTRUCTS, CONFIRMATORY, MANIPULATION, STIMULUS_LABELS

LABEL = {c.key: c.label for c in CONSTRUCTS}
FAMILY = {c.key: c.family for c in CONSTRUCTS}
EXPECTED = {c.key: c.expected for c in CONSTRUCTS}


def _wide(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """participant x construct x condition -> columns (construct, Sync/Async)."""
    w = df.pivot_table(index="vm", columns=["construct", "condition"], values=col, aggfunc="first")
    return w


def design_summary(interviews: list[Interview]) -> dict[str, Any]:
    by_vm = defaultdict(dict)
    for iv in interviews:
        by_vm[iv.vm][iv.condition] = iv
    vms = sorted(by_vm)
    seq = np.array([1 if by_vm[v]["Sync"].period == 1 else 0 for v in vms])
    seg_s = np.array([by_vm[v]["Sync"].n_participant_segments for v in vms], float)
    seg_a = np.array([by_vm[v]["Async"].n_participant_segments for v in vms], float)
    rel_s = np.array([by_vm[v]["Sync"].n_relations for v in vms], float)
    rel_a = np.array([by_vm[v]["Async"].n_relations for v in vms], float)
    out = {"n_participants": len(vms), "sync_first": int(seq.sum()), "async_first": int((1 - seq).sum())}
    for name, a, b in (("participant_segments", seg_s, seg_a), ("relations", rel_s, rel_a)):
        y1 = np.where(seq == 1, a, b)
        y2 = np.where(seq == 1, b, a)
        cx = S.crossover_continuous(seq, y1, y2, n_perm=5000)
        out[name] = {"sync_mean": float(a.mean()), "async_mean": float(b.mean()),
                     "sync_sd": float(a.std(ddof=1)), "async_sd": float(b.std(ddof=1)),
                     "period1_mean": float(y1.mean()), "period2_mean": float(y2.mean()),
                     "treatment_tau": cx["tau"], "treatment_p": cx["p_perm"],
                     "period_effect": cx["period_effect"]}
    return out


# ============================================================================ E1 Sync vs Async
def e1_sync_async(df: pd.DataFrame, outcome: str = "affirmed") -> pd.DataFrame:
    """Participant-level prevalence contrast per construct (primary: affirmed >= 1 stated claim)."""
    rows = []
    for key in [c.key for c in CONSTRUCTS]:
        sub = df[df.construct == key].pivot_table(index="vm", columns="condition", values=[outcome, "period"],
                                                  aggfunc="first")
        sub = sub.dropna(subset=[(outcome, "Sync"), (outcome, "Async")])
        ys, ya = sub[(outcome, "Sync")].to_numpy(int), sub[(outcome, "Async")].to_numpy(int)
        seq = (sub[("period", "Sync")].to_numpy(int) == 1).astype(int)
        n = len(ys)
        a = int(np.sum((ys == 1) & (ya == 1)))
        b = int(np.sum((ys == 1) & (ya == 0)))
        c = int(np.sum((ys == 0) & (ya == 1)))
        d = n - a - b - c
        rd, lo, hi = S.newcombe_paired_diff(a, b, c, d)
        orr, olo, ohi = S.conditional_or(b, c)
        y1 = np.where(seq == 1, ys, ya)
        y2 = np.where(seq == 1, ya, ys)
        mg = S.mainland_gart(seq, y1, y2)
        rows.append({
            "construct": key, "label": LABEL[key], "family": FAMILY[key], "expected": EXPECTED[key],
            "n_pairs": n, "n_sync": a + b, "n_async": a + c, "prev_sync": (a + b) / n, "prev_async": (a + c) / n,
            "both": a, "sync_only": b, "async_only": c, "neither": d,
            "risk_diff": rd, "rd_ci_low": lo, "rd_ci_high": hi,
            "cond_or": orr, "or_ci_low": olo, "or_ci_high": ohi,
            "p_mcnemar": S.mcnemar_exact(b, c), "p_mainland_gart": mg["p"],
            "n_ever": int(np.sum((ys == 1) | (ya == 1))),
        })
    res = pd.DataFrame(rows)
    res["p_primary"] = res["p_mainland_gart"]
    res["p_adj"] = np.nan
    res["adjustment"] = ""
    for fam, method in (("confirmatory", "holm"), ("manipulation_check", "holm"), ("exploratory", "bh")):
        m = res.family == fam
        if m.any():
            adj = S.holm(res.loc[m, "p_primary"].tolist()) if method == "holm" else S.bh(res.loc[m, "p_primary"].tolist())
            res.loc[m, "p_adj"] = adj
            res.loc[m, "adjustment"] = f"{method} within {fam}"
    return res


def e1_sensitivity(df: pd.DataFrame) -> pd.DataFrame:
    """Conditional logistic regression for matched pairs: affirmed ~ Sync + period2 + log(segments) [+ probed].

    With two observations per participant the conditional likelihood equals a no-intercept logistic
    regression, over discordant pairs, of [Sync interview is the positive one] on x_Sync - x_Async;
    the constant column (Sync diff = 1) then carries log OR(Sync). Covariates without within-pair
    variation among discordant pairs are dropped (reported in `covariates`).
    """
    rows = []
    has_probe = df["probed"].notna().all()
    for key in [c.key for c in CONSTRUCTS]:
        sub = df[df.construct == key].copy()
        sub["period2"] = (sub.period == 2).astype(float)
        sub["log_seg"] = np.log(sub.n_segments.clip(lower=1))
        if has_probe:
            sub["probed"] = sub["probed"].astype(float)
        cands = ["period2", "log_seg"] + (["probed"] if has_probe else [])
        w = sub.pivot_table(index="vm", columns="condition", values=["affirmed"] + cands, aggfunc="first")
        disc = w[("affirmed", "Sync")] != w[("affirmed", "Async")]
        wd = w[disc]
        y = (wd[("affirmed", "Sync")] == 1).astype(float).to_numpy()
        X = {"sync": np.ones(len(wd))}
        for c in cands:
            diff = (wd[(c, "Sync")] - wd[(c, "Async")]).to_numpy(float)
            if len(diff) > 1 and np.ptp(diff) > 1e-9:  # must vary, else collinear with the Sync term
                X[c] = diff
        Xm = pd.DataFrame(X)
        row = {"construct": key, "n_discordant": int(disc.sum()), "covariates": "+".join(Xm.columns)}
        if disc.sum() < 5:
            row.update({"or_sync": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p": np.nan, "note": "<5 discordant"})
        else:
            fit = S.firth_logit(Xm.to_numpy(float), y)
            b, se, pv = fit["coef"][0], fit["se"][0], fit["p"][0]
            row.update({"or_sync": float(np.exp(b)), "ci_low": float(np.exp(b - 1.96 * se)),
                        "ci_high": float(np.exp(b + 1.96 * se)), "p": float(pv),
                        "note": "Firth penalized; p from penalized LR test" + (
                            "; UNSTABLE (CI not interpretable)" if se > 3 else "")})
        rows.append(row)
    return pd.DataFrame(rows)


def e1_intensity(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Secondary: affirmed claims per 100 participant segments, period-adjusted crossover test."""
    rows = []
    for key in [c.key for c in CONSTRUCTS]:
        sub = df[df.construct == key].copy()
        sub["rate"] = 100 * sub.n_affirmed / sub.n_segments.clip(lower=1)
        w = sub.pivot_table(index="vm", columns="condition", values=["rate", "period"], aggfunc="first").dropna()
        ys, ya = w[("rate", "Sync")].to_numpy(float), w[("rate", "Async")].to_numpy(float)
        seq = (w[("period", "Sync")].to_numpy(int) == 1).astype(int)
        y1, y2 = np.where(seq == 1, ys, ya), np.where(seq == 1, ya, ys)
        cx = S.crossover_continuous(seq, y1, y2, n_perm=5000, rng=rng)
        rows.append({"construct": key, "rate_sync_mean": ys.mean(), "rate_async_mean": ya.mean(),
                     "n_nonzero_pairs": int(np.sum((ys != 0) | (ya != 0))), **cx})
    res = pd.DataFrame(rows)
    res["p_bh"] = S.bh(res["p_perm"].tolist())
    return res


# ============================================================================ E2 Polarity
def e2_polarity(df: pd.DataFrame, e1_aff: pd.DataFrame, e1_mention: pd.DataFrame) -> pd.DataFrame:
    rows = []
    has_probe = df["probed"].notna().all()
    for key in [c.key for c in CONSTRUCTS]:
        sub = df[df.construct == key]
        n_aff = int(sub.n_affirmed.sum())
        n_neg = int(sub.n_negated.sum())
        per_vm = sub.groupby("vm").agg(aff=("affirmed", "max"), ment=("mentioned", "max"),
                                       negonly=("negated_only", "max"))
        a1 = e1_aff.set_index("construct").loc[key]
        m1 = e1_mention.set_index("construct").loc[key]
        sig = lambda r: (r.rd_ci_low > 0) or (r.rd_ci_high < 0)
        row = {
            "construct": key, "label": LABEL[key],
            "claims_affirmed": n_aff, "claims_negated": n_neg,
            "negation_share": n_neg / (n_aff + n_neg) if n_aff + n_neg else np.nan,
            "participants_mention_any": int(per_vm.ment.sum()),
            "participants_affirm_any": int(per_vm.aff.sum()),
            "participants_never_affirm_but_mention": int(((per_vm.ment == 1) & (per_vm.aff == 0)).sum()),
            "interviews_mentioned": int(sub.mentioned.sum()), "interviews_affirmed": int(sub.affirmed.sum()),
            "interviews_negated_only": int(sub.negated_only.sum()),
            "rd_negation_blind": m1.risk_diff, "rd_blind_ci": f"[{m1.rd_ci_low:+.2f}, {m1.rd_ci_high:+.2f}]",
            "rd_polarity_aware": a1.risk_diff, "rd_aware_ci": f"[{a1.rd_ci_low:+.2f}, {a1.rd_ci_high:+.2f}]",
            "sign_flip": bool(np.sign(m1.risk_diff) != np.sign(a1.risk_diff) and m1.risk_diff != 0 and a1.risk_diff != 0),
            "ci_excludes_zero_blind": bool(sig(m1)), "ci_excludes_zero_aware": bool(sig(a1)),
        }
        row["conclusion_changes"] = row["sign_flip"] or (row["ci_excludes_zero_blind"] != row["ci_excludes_zero_aware"])
        if has_probe:
            probed = sub[sub.probed == 1]
            row["interviews_probed"] = int(len(probed))
            row["denial_given_probe"] = float(probed.negated_only.mean()) if len(probed) else np.nan
            row["affirm_given_probe"] = float(probed.affirmed.mean()) if len(probed) else np.nan
            row["affirm_given_no_probe"] = float(sub[sub.probed == 0].affirmed.mean()) if (sub.probed == 0).any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# ============================================================================ E3 Attributions
def e3_attributions(interviews: list[Interview]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Explicit participant-reported attributions: stimulus -> [causal predicate] -> experience."""
    per_vm_cond: dict[tuple[str, str], dict[str, set]] = defaultdict(lambda: defaultdict(set))
    totals = Counter()
    for iv in interviews:
        for a in iv.attributions:
            totals["non_participant_edges"] += 1
            totals["causal_predicate" if a["causal"] else "appraisal_or_description"] += 1
            if a["stimulus"] is None:
                totals["unmapped_stimulus"] += 1
                continue
            if a["modality"] != "stated":
                totals["hypothetical"] += 1
                continue
            for c in a["constructs"]:
                kind = ("causal" if a["causal"] else "appraisal") + ("_neg" if a["polarity"] == "negated" else "")
                per_vm_cond[(iv.vm, iv.condition)][kind].add((a["stimulus"], c))
    vms = sorted({iv.vm for iv in interviews})
    # Co-mention baseline: stimulus mentioned anywhere (as subject) and construct affirmed anywhere.
    stim_any = defaultdict(set)
    for iv in interviews:
        for a in iv.attributions:
            if a["stimulus"]:
                stim_any[(iv.vm, iv.condition)].add(a["stimulus"])
    aff_any = {(iv.vm, iv.condition): {k for k, v in iv.affirmed.items() if v > 0} for iv in interviews}
    pairs = {p for d in per_vm_cond.values() for kind, s in d.items() for p in s}
    rows = []
    for stim, c in sorted(pairs):
        def cnt(kind, cond=None):
            return sum(1 for v in vms if any((stim, c) in per_vm_cond[(v, cd)][kind]
                                             for cd in ([cond] if cond else ["Sync", "Async"])))
        ys = np.array([int((stim, c) in per_vm_cond[(v, "Sync")]["causal"]) for v in vms])
        ya = np.array([int((stim, c) in per_vm_cond[(v, "Async")]["causal"]) for v in vms])
        b, cc = int(np.sum((ys == 1) & (ya == 0))), int(np.sum((ys == 0) & (ya == 1)))
        comention = sum(1 for v in vms if any(stim in stim_any[(v, cd)] and c in aff_any.get((v, cd), set())
                                              for cd in ("Sync", "Async")))
        rows.append({
            "stimulus": stim, "stimulus_label": STIMULUS_LABELS.get(stim, stim), "construct": c,
            "construct_label": LABEL[c],
            "participants_explicit_causal": cnt("causal"),
            "participants_causal_denied": cnt("causal_neg"),
            "participants_appraisal_only": cnt("appraisal"),
            "participants_comention": comention,
            "sync_participants": int(ys.sum()), "async_participants": int(ya.sum()),
            "p_mcnemar": S.mcnemar_exact(b, cc),
        })
    res = pd.DataFrame(rows)
    if len(res):
        res = res.sort_values(["participants_explicit_causal", "participants_appraisal_only"], ascending=False)
        testable = res.participants_explicit_causal >= 5
        res["p_bh_testable"] = np.nan
        if testable.any():
            res.loc[testable, "p_bh_testable"] = S.bh(res.loc[testable, "p_mcnemar"].tolist())
    return res, dict(totals)


# ============================================================================ E4 Manipulation check moderation
def e4_noticers(df: pd.DataFrame) -> dict[str, Any]:
    """Who noticed the mismatch in Async, and do Sync-Async contrasts differ for them (exploratory)?"""
    w = df[df.construct == "mismatch_detected"].pivot_table(index="vm", columns="condition", values="affirmed")
    noticers = set(w.index[(w["Async"] == 1)])
    out = {"async_noticers": len(noticers), "n": len(w),
           "sync_false_alarm": int((w["Sync"] == 1).sum()),
           "noticed_in_async_only": int(((w["Async"] == 1) & (w["Sync"] == 0)).sum())}
    strata = {}
    for key in CONFIRMATORY:
        sub = df[df.construct == key].pivot_table(index="vm", columns="condition", values="affirmed")
        res = {}
        for name, mask in (("noticers", sub.index.isin(noticers)), ("non_noticers", ~sub.index.isin(noticers))):
            s = sub[mask]
            b = int(((s.Sync == 1) & (s.Async == 0)).sum())
            c = int(((s.Sync == 0) & (s.Async == 1)).sum())
            res[name] = {"n": int(mask.sum()), "sync_only": b, "async_only": c,
                         "risk_diff": (b - c) / mask.sum() if mask.sum() else np.nan,
                         "p_mcnemar": S.mcnemar_exact(b, c)}
        # Breslow-Day-like check replaced by exact test on discordant pairs between strata
        t = [[res["noticers"]["sync_only"], res["noticers"]["async_only"]],
             [res["non_noticers"]["sync_only"], res["non_noticers"]["async_only"]]]
        res["interaction_fisher_p"] = float(st.fisher_exact(t).pvalue) if np.sum(t) and all(map(sum, t)) else np.nan
        strata[key] = res
    out["strata"] = strata
    return out


# ============================================================================ E5 Co-occurrence
def e5_cooccurrence(df: pd.DataFrame, rng: np.random.Generator, n_null: int = 2000,
                    min_prev: int = 5) -> tuple[pd.DataFrame, list[str]]:
    """Participant-level co-reporting (affirmed in either session) vs curveball null (fixed margins)."""
    M = df.groupby(["vm", "construct"]).affirmed.max().unstack(fill_value=0)
    keep = [c for c in M.columns if min_prev <= M[c].sum() <= len(M) - min_prev
            and c not in ("mismatch_detected", "synchrony_perceived")]
    X = M[keep].to_numpy(int)
    k = len(keep)
    obs = np.array([[S.log_or(X[:, i], X[:, j]) if i != j else 0 for j in range(k)] for i in range(k)])
    null = np.zeros((n_null, k, k))
    for t in range(n_null):
        Y = S.curveball(X, rng)
        for i in range(k):
            for j in range(i + 1, k):
                null[t, i, j] = null[t, j, i] = S.log_or(Y[:, i], Y[:, j])
    rows = []
    for i in range(k):
        for j in range(i + 1, k):
            nd = null[:, i, j]
            p = (np.sum(np.abs(nd - nd.mean()) >= abs(obs[i, j] - nd.mean())) + 1) / (n_null + 1)
            rows.append({"a": keep[i], "b": keep[j], "label_a": LABEL[keep[i]], "label_b": LABEL[keep[j]],
                         "n_a": int(X[:, i].sum()), "n_b": int(X[:, j].sum()), "n_both": int((X[:, i] & X[:, j]).sum()),
                         "log_or": obs[i, j], "null_mean": float(nd.mean()), "excess": obs[i, j] - nd.mean(),
                         "p_perm": float(p)})
    res = pd.DataFrame(rows)
    res["p_bh"] = S.bh(res.p_perm.tolist()) if len(res) else []
    return res.sort_values("p_perm"), keep


# ============================================================================ E6 Profiles
def e6_profiles(df: pd.DataFrame, rng: np.random.Generator, k_max: int = 4, n_null: int = 100,
                n_boot: int = 100) -> dict[str, Any]:
    M = df.groupby(["vm", "construct"]).affirmed.max().unstack(fill_value=0)
    # Manipulation-check constructs depend on condition, not on the person: excluded from profiles.
    keep = [c for c in M.columns if 4 <= M[c].sum() <= len(M) - 4 and FAMILY[c] != "manipulation_check"]
    X = M[keep].to_numpy(float)
    fits = {k: S.bernoulli_lca(X, k, rng) for k in range(1, k_max + 1)}
    bic = {k: f["bic"] for k, f in fits.items()}
    best_k = min(bic, key=bic.get)
    gain_obs = bic[1] - bic[2]
    null_gain = []
    for _ in range(n_null):
        Xp = np.column_stack([rng.permutation(col) for col in X.T])
        null_gain.append(S.bernoulli_lca(Xp, 1, rng, n_starts=1)["bic"] - S.bernoulli_lca(Xp, 2, rng, n_starts=8)["bic"])
    p_null = (np.sum(np.array(null_gain) >= gain_obs) + 1) / (n_null + 1)
    out: dict[str, Any] = {"constructs": keep, "bic": bic, "best_k_bic": best_k,
                           "bic_gain_k2_vs_k1": float(gain_obs), "null_gain_mean": float(np.mean(null_gain)),
                           "null_gain_95": float(np.percentile(null_gain, 95)), "p_k2_vs_null": float(p_null)}
    f2 = fits[2]
    labels = f2["labels"]
    aris = []
    for _ in range(n_boot):
        idx = rng.choice(len(X), len(X), replace=True)
        fb = S.bernoulli_lca(X[idx], 2, rng, n_starts=8)
        # Predict classes for all original participants with the bootstrap model.
        th, pi = fb["theta"], fb["pi"]
        lr = X @ np.log(th).T + (1 - X) @ np.log(1 - th).T + np.log(pi)
        aris.append(S.adjusted_rand(labels, lr.argmax(axis=1)))
    sizes = np.bincount(labels, minlength=2)
    # Length check: are classes just talkativeness?
    seg = df.groupby("vm").n_segments.mean().reindex(M.index).to_numpy(float)
    mw = st.mannwhitneyu(seg[labels == 0], seg[labels == 1]) if sizes.min() > 0 else None
    out["k2"] = {
        "sizes": sizes.tolist(), "entropy_r2": f2["entropy_r2"],
        "bootstrap_ari_mean": float(np.mean(aris)), "bootstrap_ari_sd": float(np.std(aris)),
        "endorsement": {keep[j]: [float(f2["theta"][0, j]), float(f2["theta"][1, j])] for j in range(len(keep))},
        "mean_segments_per_class": [float(seg[labels == g].mean()) if sizes[g] else np.nan for g in (0, 1)],
        "length_mannwhitney_p": float(mw.pvalue) if mw else np.nan,
        "constructs_per_participant_per_class": [float(X[labels == g].sum(axis=1).mean()) if sizes[g] else np.nan
                                                 for g in (0, 1)],
    }
    # Session-level concordance: does a person's Sync and Async interview land in the same class?
    Mi = df.pivot_table(index=["vm", "condition"], columns="construct", values="affirmed").fillna(0)[keep]
    th, pi = f2["theta"], f2["pi"]
    lr = Mi.to_numpy(float) @ np.log(th).T + (1 - Mi.to_numpy(float)) @ np.log(1 - th).T + np.log(pi)
    Mi = Mi.assign(cls=lr.argmax(axis=1))
    cls = Mi["cls"].unstack("condition")
    conc = float((cls["Sync"] == cls["Async"]).mean())
    null_conc = [float((cls["Sync"].to_numpy() == rng.permutation(cls["Async"].to_numpy())).mean()) for _ in range(5000)]
    out["k2"]["session_concordance"] = conc
    out["k2"]["session_concordance_null_mean"] = float(np.mean(null_conc))
    out["k2"]["session_concordance_p"] = float((np.sum(np.array(null_conc) >= conc) + 1) / 5001)
    out["k2"]["class_by_condition"] = {cond: np.bincount(cls[cond].to_numpy(int), minlength=2).tolist()
                                       for cond in ("Sync", "Async")}
    return out


# ============================================================================ E7 Individual sensitivity
def _jaccard_dist(a: np.ndarray, b: np.ndarray) -> float:
    u = np.sum((a == 1) | (b == 1))
    return float(1 - np.sum((a == 1) & (b == 1)) / u) if u else 0.0


def e7_sensitivity(df: pd.DataFrame, rng: np.random.Generator) -> dict[str, Any]:
    keys = [c.key for c in CONSTRUCTS if c.family != "manipulation_check"]
    P = df[df.construct.isin(keys)].pivot_table(index=["vm", "condition"], columns="construct",
                                                values="affirmed").fillna(0)[keys]
    vms = sorted(P.index.get_level_values(0).unique())
    Sm = np.array([P.loc[(v, "Sync")].to_numpy() for v in vms])
    Am = np.array([P.loc[(v, "Async")].to_numpy() for v in vms])
    D = np.array([[_jaccard_dist(Sm[i], Am[j]) for j in range(len(vms))] for i in range(len(vms))])
    within = np.diag(D)
    between = D[~np.eye(len(vms), dtype=bool)]
    # Participant-level percentile of own distance among own row/column (lower = more self-similar).
    pct = np.array([np.mean(np.concatenate([D[i, np.arange(len(vms)) != i], D[np.arange(len(vms)) != i, i]]) <= D[i, i])
                    for i in range(len(vms))])
    # Permutation: shuffle Async partners.
    obs = within.mean()
    null = [np.mean(D[np.arange(len(vms)), rng.permutation(len(vms))]) for _ in range(5000)]
    p = (np.sum(np.array(null) <= obs) + 1) / 5001
    seg = df.groupby(["vm", "condition"]).n_segments.first().unstack().reindex(vms)
    dlen = np.abs(np.log(seg.Sync.clip(lower=1)) - np.log(seg.Async.clip(lower=1))).to_numpy()
    meanlen = np.log(seg.mean(axis=1).clip(lower=1)).to_numpy()
    r_len = st.spearmanr(within, dlen)
    r_mean = st.spearmanr(within, meanlen)
    period = df[df.construct == keys[0]].pivot_table(index="vm", columns="condition", values="period").reindex(vms)
    sync_first = (period.Sync == 1).to_numpy()
    mw = st.mannwhitneyu(within[sync_first], within[~sync_first])
    notice = df[df.construct == "mismatch_detected"].pivot_table(index="vm", columns="condition",
                                                                  values="affirmed").reindex(vms)
    noticed = (notice.Async == 1).to_numpy()
    mw_n = st.mannwhitneyu(within[noticed], within[~noticed]) if noticed.any() and (~noticed).any() else None
    # Direction of change per construct (sign test across participants).
    delta = Sm - Am
    change = []
    for j, k in enumerate(keys):
        up, down = int(np.sum(delta[:, j] > 0)), int(np.sum(delta[:, j] < 0))
        change.append({"construct": k, "sync_gain": up, "async_gain": down})
    return {
        "within_mean": float(obs), "within_median": float(np.median(within)),
        "between_mean": float(between.mean()), "between_median": float(np.median(between)),
        "p_within_lt_between": float(p), "null_mean": float(np.mean(null)),
        "share_participants_more_self_similar_than_median": float(np.mean(pct < 0.5)),
        "spearman_within_vs_abs_logdiff_length": [float(r_len.statistic), float(r_len.pvalue)],
        "spearman_within_vs_mean_length": [float(r_mean.statistic), float(r_mean.pvalue)],
        "within_sync_first_median": float(np.median(within[sync_first])),
        "within_async_first_median": float(np.median(within[~sync_first])),
        "order_mannwhitney_p": float(mw.pvalue),
        "within_noticers_median": float(np.median(within[noticed])) if noticed.any() else np.nan,
        "within_non_noticers_median": float(np.median(within[~noticed])) if (~noticed).any() else np.nan,
        "noticers_mannwhitney_p": float(mw_n.pvalue) if mw_n else np.nan,
        "within_distances": within.tolist(), "between_distances_sample": rng.choice(between, min(2000, len(between)),
                                                                                    replace=False).tolist(),
        "change_counts": change,
    }


# ============================================================================ E8 Period / order
def e8_period(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key in [c.key for c in CONSTRUCTS]:
        w = df[df.construct == key].pivot_table(index="vm", columns="period", values="affirmed")
        p1, p2 = w[1].to_numpy(int), w[2].to_numpy(int)
        sync_period = df[df.construct == key].pivot_table(index="vm", columns="condition", values="period")
        sync_first = (sync_period.reindex(w.index)["Sync"] == 1).to_numpy()
        # Period effect adjusted for condition (Mainland-Gart with roles swapped): among discordant
        # participants, is "positive in period 1" equally frequent in both sequences once condition is
        # accounted for? Equivalent Fisher table: sequence x (Sync-only vs Async-only).
        disc = p1 != p2
        pos_sync = np.where(sync_first, p1 == 1, p2 == 1)
        t = [[int(np.sum(disc & sync_first & pos_sync)), int(np.sum(disc & sync_first & ~pos_sync))],
             [int(np.sum(disc & ~sync_first & ~pos_sync)), int(np.sum(disc & ~sync_first & pos_sync))]]
        # rows: SF, AF ; cols: (period-1 positive, period-2 positive) -> period effect = both rows favour col 0
        n_d = int(disc.sum())
        seq_tab = {"sync_first_p1only": t[0][0], "sync_first_p2only": t[0][1],
                   "async_first_p1only": t[1][0], "async_first_p2only": t[1][1]}
        b, c = int(np.sum((p1 == 1) & (p2 == 0))), int(np.sum((p1 == 0) & (p2 == 1)))
        a = int(np.sum((p1 == 1) & (p2 == 1)))
        rd, lo, hi = S.newcombe_paired_diff(a, b, c, len(p1) - a - b - c)
        rows.append({"construct": key, "prev_first": p1.mean(), "prev_second": p2.mean(), "first_only": b,
                     "second_only": c, "rd_first_minus_second": rd, "ci_low": lo, "ci_high": hi,
                     "p_mcnemar": S.mcnemar_exact(b, c), **seq_tab,
                     # Period effect adjusted for condition: sequence x (Sync-only, Async-only) Fisher test.
                     "p_period_adj_condition": float(st.fisher_exact(
                         [[t[0][0], t[0][1]], [t[1][1], t[1][0]]]).pvalue) if n_d else 1.0})
    res = pd.DataFrame(rows)
    res["p_bh"] = S.bh(res.p_mcnemar.tolist())
    return res


# ============================================================================ E9 OBE-like reporters
def e9_obe_like(df: pd.DataFrame) -> dict[str, Any]:
    core = ["disembodiment", "self_location_shift"]
    w = df[df.construct.isin(core)].groupby(["vm", "condition"]).affirmed.max().unstack()
    by_vm = w.max(axis=1)
    reporters = set(by_vm.index[by_vm == 1])
    both = int(((w.Sync == 1) & (w.Async == 1)).sum())
    out = {"definition": "affirmed, stated disembodiment OR self-location-shift claim (seeing-verbs excluded)",
           "n_reporters": len(reporters), "n_total": len(by_vm),
           "sync_only": int(((w.Sync == 1) & (w.Async == 0)).sum()),
           "async_only": int(((w.Sync == 0) & (w.Async == 1)).sum()), "both_sessions": both}
    out["p_mcnemar"] = S.mcnemar_exact(out["sync_only"], out["async_only"])
    rows = []
    P = df.groupby(["vm", "construct"]).affirmed.max().unstack(fill_value=0)
    for key in [c.key for c in CONSTRUCTS if c.key not in core]:
        r = P.loc[P.index.isin(reporters), key]
        o = P.loc[~P.index.isin(reporters), key]
        if len(r) == 0 or len(o) == 0:
            continue
        t = [[int(r.sum()), int(len(r) - r.sum())], [int(o.sum()), int(len(o) - o.sum())]]
        rows.append({"construct": key, "prev_reporters": r.mean(), "prev_others": o.mean(),
                     "diff": r.mean() - o.mean(), "p_fisher": float(st.fisher_exact(t).pvalue)})
    tab = pd.DataFrame(rows)
    if len(tab):
        tab["p_bh"] = S.bh(tab.p_fisher.tolist())
    out["co_reported"] = tab.sort_values("p_fisher").to_dict("records") if len(tab) else []
    seg = df.groupby("vm").n_segments.mean()
    if reporters and len(reporters) < len(seg):
        out["segments_reporters_median"] = float(seg[seg.index.isin(reporters)].median())
        out["segments_others_median"] = float(seg[~seg.index.isin(reporters)].median())
        out["segments_mannwhitney_p"] = float(st.mannwhitneyu(seg[seg.index.isin(reporters)],
                                                              seg[~seg.index.isin(reporters)]).pvalue)
    return out


# ============================================================================ E10 Spontaneous vs prompted
def e10_probing(df: pd.DataFrame, interviews: list[Interview]) -> dict[str, Any]:
    if not df["probed"].notna().all():
        return {"available": False, "reason": "transcripts not found: probing control skipped"}
    rows = []
    for key in [c.key for c in CONSTRUCTS]:
        sub = df[df.construct == key]
        w = sub.pivot_table(index="vm", columns="condition", values="probed")
        b, c = int(((w.Sync == 1) & (w.Async == 0)).sum()), int(((w.Sync == 0) & (w.Async == 1)).sum())
        aff = sub[sub.affirmed == 1]
        ws = sub.pivot_table(index="vm", columns="condition", values="spontaneous_affirmed")
        bs, cs = int(((ws.Sync == 1) & (ws.Async == 0)).sum()), int(((ws.Sync == 0) & (ws.Async == 1)).sum())
        a_s = int(((ws.Sync == 1) & (ws.Async == 1)).sum())
        rd, lo, hi = S.newcombe_paired_diff(a_s, bs, cs, len(ws) - a_s - bs - cs)
        rows.append({
            "construct": key, "probed_sync": float(w.Sync.mean()), "probed_async": float(w.Async.mean()),
            "p_probe_imbalance": S.mcnemar_exact(b, c),
            "share_affirmed_spontaneous": float(aff.spontaneous_affirmed.mean()) if len(aff) else np.nan,
            "spont_prev_sync": float(ws.Sync.mean()), "spont_prev_async": float(ws.Async.mean()),
            "spont_rd": rd, "spont_ci_low": lo, "spont_ci_high": hi, "spont_p_mcnemar": S.mcnemar_exact(bs, cs),
        })
    phases = defaultdict(Counter)
    for iv in interviews:
        for k, ph in iv.phases.items():
            for p in ph:
                phases[k][p] += 1
    return {"available": True, "table": pd.DataFrame(rows),
            "qualifier_phases": {k: dict(v) for k, v in phases.items()}}


# ============================================================================ Optional questionnaire validation
def questionnaire_validation(df: pd.DataFrame, qpath, mapping: dict[str, str]) -> pd.DataFrame:
    """CSV with columns vm, condition, <score columns>. mapping: score column -> construct key.

    Reports point-biserial correlation (construct presence vs score), concordance of the
    paired Sync-Async change, and how many interviews report the construct with a low score.
    """
    q = pd.read_csv(qpath)
    q["vm"] = q["vm"].str.upper()
    rows = []
    for col, key in mapping.items():
        sub = df[df.construct == key].merge(q[["vm", "condition", col]], on=["vm", "condition"]).dropna(subset=[col])
        if len(sub) < 10:
            continue
        r = st.pointbiserialr(sub.affirmed, sub[col])
        w = sub.pivot_table(index="vm", columns="condition", values=["affirmed", col]).dropna()
        dk = w[("affirmed", "Sync")] - w[("affirmed", "Async")]
        dq = w[(col, "Sync")] - w[(col, "Async")]
        rc = st.spearmanr(dk, dq) if len(w) > 5 else None
        low = sub[col] <= sub[col].median()
        rows.append({"score": col, "construct": key, "n_interviews": len(sub), "r_pointbiserial": r.statistic,
                     "p": r.pvalue, "rho_paired_change": rc.statistic if rc else np.nan,
                     "p_change": rc.pvalue if rc else np.nan,
                     "reported_with_low_score": int((sub.affirmed[low] == 1).sum())})
    return pd.DataFrame(rows)
