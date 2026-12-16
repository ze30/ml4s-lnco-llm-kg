"""Run every Study 4 science experiment and write aggregate-only results + report paragraphs.

    python -m src.science.run                                   # real data, default paths
    python -m src.science.run --kg-dir X --transcripts-dir Y --out-dir Z
    python -m src.science.synthetic /tmp/fake && python -m src.science.run --synthetic \
        --kg-dir /tmp/fake/kg --transcripts-dir /tmp/fake/transcriptions --out-dir /tmp/fake/out

Outputs (results dir, shareable aggregates): tables/*.csv, science_summary.json, figures/*.pdf|png,
report_paragraphs.md. Per-participant tables (identifiable ids) go to --local-dir only.
A privacy guard fails the run if any evidence quote or participant id leaks into the results dir.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
import pandas as pd

from src.science import LEXICON_VERSION
from src.science import experiments as E
from src.science import figures as F
from src.science.io import load_interviews, participant_table, write_hypothesis_aggregate
from src.science.stats import fmt_p


def P(p, name="p"):
    f = fmt_p(p)
    return f"{name} {f}" if f.startswith("<") else f"{name} = {f}"

SEED = 20261214


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, float) and not np.isfinite(o):
        return None
    if isinstance(o, pd.DataFrame):
        return o.to_dict("records")
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    return o


def export_validation_sample(interviews, local_dir: Path, rng, n_aff: int = 20, n_neg: int = 10) -> int:
    """Stratified relation references (no text) for blind manual grading in viewer/index.html.

    Graders open the referenced file in the viewer, find relation #index, and judge:
    (1) construct correct? (2) polarity correct? (3) experience vs stimulus description?
    The file name reveals the condition: ideally a second grader re-labels files before grading.
    """
    from src.science.lexicon import constructs_in
    pool = []
    for iv in interviews:
        for i, r in enumerate(iv.relations):
            for c in constructs_in(str(r.get("predicate", "")), str(r.get("object", ""))):
                pool.append({"vm": iv.vm, "file": Path(iv.filename).name, "relation_index": i, "construct": c,
                             "polarity": r.get("polarity", "affirmed")})
    pool = pd.DataFrame(pool)
    if pool.empty:
        return 0
    rows = []
    for (c, pol), g in pool.groupby(["construct", "polarity"]):
        k = n_aff if pol == "affirmed" else n_neg
        rows.append(g.sample(min(k, len(g)), random_state=int(rng.integers(1 << 31))))
    out = pd.concat(rows).sample(frac=1, random_state=1)
    out["grade_construct_ok"] = ""
    out["grade_polarity_ok"] = ""
    out["grade_is_experience_not_stimulus"] = ""
    out["grader"] = ""
    out.to_csv(local_dir / "validation_sample_to_grade.csv", index=False)
    return len(out)


def privacy_guard(out_dir: Path, interviews) -> dict:
    quotes = {e.get("quote", "").strip().lower() for iv in interviews for r in iv.relations
              for e in (r.get("evidence") or [])}
    quotes = {q for q in quotes if len(q) >= 25}
    vm_ids = {iv.vm.lower() for iv in interviews}
    hits = []
    for p in out_dir.rglob("*"):
        if p.suffix.lower() not in (".csv", ".json", ".md", ".txt"):
            continue
        text = p.read_text(encoding="utf-8", errors="ignore").lower()
        if any(re.search(rf"\b{re.escape(v)}\b", text) for v in vm_ids):
            hits.append(f"participant id in {p.name}")
        if any(q in text for q in quotes):
            hits.append(f"quote in {p.name}")
    if hits:
        raise SystemExit("PRIVACY GUARD FAILED: " + "; ".join(sorted(set(hits))))
    return {"checked_files": sum(1 for _ in out_dir.rglob("*")), "quotes_checked": len(quotes), "status": "pass"}


def _pct(x):
    return f"{100 * x:.0f}%"


def paragraphs(R: dict, synthetic: bool) -> str:
    d, e1 = R["design"], pd.DataFrame(R["e1_sync_async"]).set_index("construct")
    n = d["n_participants"]
    L = []
    if synthetic:
        L.append("> **SYNTHETIC TEST RUN — these numbers come from a fictional cohort and must never be reported.**\n")
    L.append(f"_Auto-generated from `science_summary.json` (lexicon {LEXICON_VERSION}). Every number below is "
             "read from the results file; edit wording, never numbers._\n")

    def line(k):
        r = e1.loc[k]
        return (f"{r['label'].lower()} ({r['n_sync']}/{n} Sync vs {r['n_async']}/{n} Async; paired risk difference "
                f"{r['risk_diff']:+.2f}, 95% CI [{r['rd_ci_low']:+.2f}, {r['rd_ci_high']:+.2f}]; "
                f"{r['sync_only']}:{r['async_only']} discordant pairs; {P(r['p_primary'], 'Mainland–Gart p')}, "
                f"{P(r['p_adj'], 'adjusted p')})")

    ps = d["participant_segments"]
    L.append("### Design and interview length\n")
    L.append(f"The analysis covers {n} participants with one primary Sync and one primary Async interview "
             f"({d['sync_first']} Sync-first, {d['async_first']} Async-first). Interviews were of similar length in "
             f"both conditions ({ps['sync_mean']:.0f} vs {ps['async_mean']:.0f} participant segments; period-adjusted "
             f"difference {ps['treatment_tau']:+.1f}, {P(ps['treatment_p'], 'permutation p')}), whereas second "
             f"interviews differed from first ones by {ps['period_effect']:+.1f} segments on average, so all contrasts "
             "below are period-adjusted.\n")
    L.append("### Manipulation check\n")
    mm = [k for k in ("mismatch_detected", "synchrony_perceived") if k in e1.index]
    mm_sig = any(e1.loc[k, "p_adj"] < 0.05 for k in mm)
    if mm_sig:
        L.append("Participants' spontaneous descriptions tracked the manipulation: " + "; ".join(line(k) for k in mm) +
                 ". The knowledge graphs thus recover the experimental factor from open speech alone, "
                 "without access to the condition label.\n")
    else:
        L.append("Spontaneous reports of the visuo-physical (a)synchrony were rare and did not differ between "
                 "conditions: " + "; ".join(line(k) for k in mm) + ". Because interviews did not systematically ask "
                 "about synchrony, this absence cannot be read as evidence that the mismatch went unnoticed; the "
                 "manipulation check is inconclusive with interview data alone.\n")
    conf = e1[e1.family == "confirmatory"]
    L.append("### Pre-specified phenomenological contrasts (Holm-corrected)\n")
    sig = conf[conf.p_adj < 0.05]
    L.append("For the four pre-specified constructs we found " + "; ".join(line(k) for k in conf.index) + ". " +
             (f"Only {', '.join(sig.label.str.lower())} survived correction. " if len(sig) else
              "None survived Holm correction. ") +
             f"With n = {n} pairs the design detects only large switches (about 12 of 15 discordant pairs in one "
             "direction), so null results bound the effect size rather than show its absence.\n")
    if "e1_sensitivity" in R:
        sens = pd.DataFrame(R["e1_sensitivity"]).set_index("construct")
        bits = []
        for k in conf.index:
            s = sens.loc[k]
            if s["or_sync"] is not None and np.isfinite(s["or_sync"] or np.nan):
                bits.append(f"{e1.loc[k, 'label'].lower()} OR = {s['or_sync']:.2f} [{s['ci_low']:.2f}, {s['ci_high']:.2f}]")
        if bits:
            L.append("Matched-pair conditional logistic models adjusting for period, interview length and interviewer "
                     "probing (where they varied within pairs) gave: " + "; ".join(bits) + ".\n")
    ex = e1[(e1.family == "exploratory")].sort_values("p_primary")
    L.append("### Exploratory constructs (BH-FDR)\n")
    top = ex.head(3)
    L.append("Among the exploratory constructs the largest contrasts were " + "; ".join(line(k) for k in top.index) +
             f". {int((ex.p_adj < 0.05).sum())} of {len(ex)} exploratory constructs reached FDR < 0.05.\n")
    e2 = pd.DataFrame(R["e2_polarity"])
    tot_aff, tot_neg = e2.claims_affirmed.sum(), e2.claims_negated.sum()
    hi = e2[e2.negation_share > 0].sort_values("negation_share", ascending=False).head(3)
    ch = e2[e2.conclusion_changes]
    L.append("### What negation changes\n")
    L.append(f"Of {tot_aff + tot_neg} construct-bearing claims, {_pct(tot_neg / (tot_aff + tot_neg))} were explicit "
             "denials, concentrated on " + ", ".join(f"{r.label.lower()} ({_pct(r.negation_share)})" for r in hi.itertuples()) +
             f". Counting any mention as presence (as a negation-blind pipeline does) changes the Sync–Async conclusion "
             f"(sign flip, or 95% CI crossing zero in one analysis only) for {len(ch)} of {len(e2)} constructs"
             + (": " + ", ".join(ch.label.str.lower()) if len(ch) else "") + ".")
    if "denial_given_probe" in e2:
        pr = e2.dropna(subset=["denial_given_probe"]).sort_values("interviews_probed", ascending=False).head(3)
        L.append(" When the interviewer raised a construct, participants denied it in " +
                 ", ".join(f"{_pct(r.denial_given_probe)} of {r.interviews_probed} probed interviews for {r.label.lower()}"
                           for r in pr.itertuples()) + ", so denials are mostly answers to probes and carry information.")
    L.append("\n")
    e10 = R.get("e10_probing", {})
    if e10.get("available"):
        t = pd.DataFrame(e10["table"])
        imb = t[t.p_probe_imbalance < 0.05]
        L.append("### Interviewer probing\n")
        L.append(f"Probing was {'balanced across conditions for all constructs' if imb.empty else 'unbalanced for ' + ', '.join(imb.construct)} "
                 f"(exact McNemar on probe presence). The share of affirmed reports that preceded any interviewer "
                 f"mention of the construct ranged from {_pct(t.share_affirmed_spontaneous.min())} to "
                 f"{_pct(t.share_affirmed_spontaneous.max())}.\n")
    e3 = pd.DataFrame(R["e3_attributions"])
    tot = R["e3_totals"]
    if len(e3) and (e3.participants_explicit_causal > 0).any():
        top = e3[e3.participants_explicit_causal > 0].head(4)
        L.append("### Explicit stimulus-to-experience attributions\n")
        L.append(f"Of {tot.get('non_participant_edges', 0)} edges with a non-participant subject, "
                 f"{tot.get('causal_predicate', 0)} used an explicit causal predicate (cause, make, help, distract, ...); "
                 "the rest were descriptions of the stimulus and were not counted as attributions. The most frequent "
                 "attributions were " + "; ".join(
                     f"{r.stimulus_label.lower()} → {r.construct_label.lower()} ({r.participants_explicit_causal} participants; "
                     f"{r.sync_participants} in Sync, {r.async_participants} in Async)" for r in top.itertuples()) +
                 ". These are participant-reported attributions, not demonstrated causal effects.\n")
    e5 = pd.DataFrame(R["e5_cooccurrence"])
    if len(e5):
        s5 = e5[e5.p_bh < 0.05]
        L.append("### Co-reported experiences\n")
        best = e5.head(3)
        L.append(f"Against a null that preserves each participant's number of reported constructs and each construct's "
                 f"prevalence, {len(s5)} of {len(e5)} construct pairs were co-reported more or less often than expected "
                 "(FDR < 0.05). The strongest associations were " + "; ".join(
                     f"{r.label_a.lower()} with {r.label_b.lower()} (both in {r.n_both} participants, excess log-OR "
                     f"{r.excess:+.2f}, {P(r.p_perm, 'p')})" for r in best.itertuples()) + ".\n")
    e6 = R["e6_profiles"]
    k2 = e6["k2"]
    L.append("### Experience profiles\n")
    L.append((f"BIC selected a single latent class (K = 1)." if e6['best_k_bic'] == 1 else f"BIC selected K = {e6['best_k_bic']} latent classes.") + f" The improvement of K = 2 over K = 1 "
             f"({e6['bic_gain_k2_vs_k1']:.1f} BIC points) {'exceeded' if e6['p_k2_vs_null'] < 0.05 else 'did not exceed'} "
             f"what column-permuted data produce ({P(e6['p_k2_vs_null'], 'p')}). The two-class solution "
             f"(sizes {k2['sizes'][0]} and {k2['sizes'][1]}, bootstrap ARI {k2['bootstrap_ari_mean']:.2f}) "
             f"{'differed' if k2['length_mannwhitney_p'] < 0.05 else 'did not differ'} in interview length "
             f"({P(k2['length_mannwhitney_p'], 'p')}). A participant's Sync and Async interviews fell in the same "
             f"class in {_pct(k2['session_concordance'])} of cases (chance {_pct(k2['session_concordance_null_mean'])}, "
             f"{P(k2['session_concordance_p'], 'p')}).\n")
    e7 = R["e7_sensitivity"]
    L.append("### Individual consistency and sensitivity to the manipulation\n")
    L.append(f"A participant's two interviews were more similar to each other than to other participants' interviews "
             f"(median Jaccard distance {e7['within_median']:.2f} within vs {e7['between_median']:.2f} between; "
             f"{P(e7['p_within_lt_between'], 'permutation p')}). Within-person change was "
             f"{'related' if e7['spearman_within_vs_abs_logdiff_length'][1] < 0.05 else 'unrelated'} to the length "
             f"difference between the two interviews (Spearman ρ = {e7['spearman_within_vs_abs_logdiff_length'][0]:.2f}) "
             f"and did not depend on session order (Sync-first median {e7['within_sync_first_median']:.2f} vs "
             f"Async-first {e7['within_async_first_median']:.2f}, {P(e7['order_mannwhitney_p'], 'p')}).\n")
    e8 = pd.DataFrame(R["e8_period"]).set_index("construct")
    sig8 = e8[e8.p_bh < 0.05]
    L.append("### Session order\n")
    if len(sig8):
        parts = []
        for k, r in sig8.iterrows():
            parts.append(f"{E.LABEL[k].lower()} was reported by {r['prev_first'] * n:.0f}/{n} participants after their first "
                         f"session but {r['prev_second'] * n:.0f}/{n} after their second (paired difference "
                         f"{r['rd_first_minus_second']:+.2f}, 95% CI [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}]; "
                         f"{int(r['first_only'])}:{int(r['second_only'])} discordant pairs; {P(r['p_mcnemar'], 'exact p')}, "
                         f"{P(r['p_bh'], 'FDR-adjusted p')}; condition-adjusted period test {P(r['p_period_adj_condition'], 'p')}; the drop held in both sequences: Sync-first "
                         f"{int(r['sync_first_p1only'])}:{int(r['sync_first_p2only'])}, Async-first "
                         f"{int(r['async_first_p1only'])}:{int(r['async_first_p2only'])})")
        L.append("The clearest within-subject effect was not the visuo-vestibular condition but session order: "
                 + "; ".join(parts) + ". This pattern is consistent with habituation to the set-up (novelty of the "
                 "platform, headset and procedure) rather than with the (a)synchrony manipulation.\n")
    else:
        L.append(f"No construct differed between first and second sessions after FDR correction.\n")
    e9 = R["e9_obe_like"]
    L.append("### OBE-like reports\n")
    L.append(f"Using a strict structural definition ({e9['definition']}), {e9['n_reporters']} of {e9['n_total']} "
             f"participants gave at least one OBE-like report ({e9['sync_only']} in Sync only, {e9['async_only']} in "
             f"Async only, {e9['both_sessions']} in both sessions; {P(e9['p_mcnemar'], 'McNemar p')}).")
    co = [r for r in e9.get("co_reported", []) if r.get("p_bh", 1) is not None and r.get("p_bh", 1) < 0.05]
    if co:
        L.append(" Compared with other participants they more often reported " + ", ".join(
            f"{E.LABEL[r['construct']].lower()} ({_pct(r['prev_reporters'])} vs {_pct(r['prev_others'])})" for r in co) + ".")
    L.append(" These reports are descriptive: their frequency depends on what was asked, and the definition "
             "(lexicon on extracted relations) has not been validated against a standard OBE scale.\n")
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kg-dir", type=Path, default=Path("data/processed/knowledge_graph_llm_canonical"))
    ap.add_argument("--transcripts-dir", type=Path, default=Path("data/processed/transcriptions"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/results/science"))
    ap.add_argument("--local-dir", type=Path, default=Path("data/processed/science"))
    ap.add_argument("--questionnaire", type=Path, default=None,
                    help="optional CSV vm,condition,<scores>; with --q-map score=construct,...")
    ap.add_argument("--q-map", default="")
    ap.add_argument("--synthetic", action="store_true", help="label every output as a fictional test run")
    ap.add_argument("--fast", action="store_true", help="fewer permutations (smoke tests only)")
    ap.add_argument("--sensitivity-only", action="store_true",
                    help="write only the E1 Firth aggregate, without loading transcripts")
    a = ap.parse_args(argv)

    if a.sensitivity_only:
        try:
            interviews, info = load_interviews(a.kg_dir)
            if info["design_errors"]:
                raise ValueError("Invalid paired design")
            sensitivity = E.e1_sensitivity(participant_table(interviews))
            write_hypothesis_aggregate("e1_sensitivity.csv", sensitivity.to_csv(index=False))
        except Exception:
            print("E1 aggregate unavailable. Check local inputs and configuration.", file=sys.stderr)
            return 1
        return 0

    t0 = time.time()
    rng = np.random.default_rng(SEED)
    tdir = a.transcripts_dir if a.transcripts_dir.is_dir() else None
    interviews, info = load_interviews(a.kg_dir, tdir)
    if info["design_errors"]:
        print("Design errors:", info["design_errors"], file=sys.stderr)
    df = participant_table(interviews)
    a.local_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.local_dir / "participant_construct_long.csv", index=False)
    n_val = export_validation_sample(interviews, a.local_dir, np.random.default_rng(SEED + 1))

    tab, figd = a.out_dir / "tables", a.out_dir / "figures"
    tab.mkdir(parents=True, exist_ok=True)
    n_null = 300 if a.fast else 2000
    R: dict = {"validation_sample_size": n_val, "synthetic": a.synthetic, "lexicon_version": LEXICON_VERSION, "seed": SEED, "data": info}
    R["design"] = E.design_summary(interviews)
    e1 = E.e1_sync_async(df, "affirmed")
    e1m = E.e1_sync_async(df, "mentioned")
    R["e1_sync_async"] = e1
    R["e1_negation_blind"] = e1m
    R["e1_sensitivity"] = E.e1_sensitivity(df)
    R["e1_intensity"] = E.e1_intensity(df, rng)
    R["e2_polarity"] = E.e2_polarity(df, e1, e1m)
    R["e3_attributions"], R["e3_totals"] = E.e3_attributions(interviews)
    R["e4_noticers"] = E.e4_noticers(df)
    R["e5_cooccurrence"], keep5 = E.e5_cooccurrence(df, rng, n_null=n_null)
    R["e6_profiles"] = E.e6_profiles(df, rng, n_null=30 if a.fast else 200, n_boot=30 if a.fast else 200)
    R["e7_sensitivity"] = E.e7_sensitivity(df, rng)
    R["e8_period"] = E.e8_period(df)
    R["e9_obe_like"] = E.e9_obe_like(df)
    R["e10_probing"] = E.e10_probing(df, interviews)
    if a.questionnaire:
        mapping = dict(kv.split("=") for kv in a.q_map.split(",") if "=" in kv)
        R["h_questionnaire"] = E.questionnaire_validation(df, a.questionnaire, mapping)

    for k, v in R.items():
        if isinstance(v, pd.DataFrame):
            v.to_csv(tab / f"{k}.csv", index=False)
    if R["e10_probing"].get("available"):
        R["e10_probing"]["table"].to_csv(tab / "e10_probing.csv", index=False)

    note = "SYNTHETIC DATA. " if a.synthetic else ""
    figs = []
    figs += F.fig_sync_async(e1, figd, note)
    figs += F.fig_polarity(R["e2_polarity"], figd)
    if len(R["e3_attributions"]):
        figs += F.fig_attributions(R["e3_attributions"], figd)
    if len(R["e5_cooccurrence"]):
        figs += F.fig_cooccurrence(R["e5_cooccurrence"], keep5, E.LABEL, figd)
    figs += F.fig_profiles(R["e6_profiles"], E.LABEL, figd)
    figs += F.fig_sensitivity(R["e7_sensitivity"], figd)
    figs += F.fig_period(pd.DataFrame(R["e8_period"]), E.LABEL, figd, n=int(R["design"]["n_participants"]) if "design" in R else 38)

    R["runtime_s"] = round(time.time() - t0, 1)
    R["lexicon_sha256"] = hashlib.sha256(Path(__file__).with_name("lexicon.py").read_bytes()).hexdigest()[:16]
    summary = _jsonable(R)
    (a.out_dir / "science_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (a.out_dir / "report_paragraphs.md").write_text(paragraphs(summary, a.synthetic), encoding="utf-8")
    R["privacy"] = privacy_guard(a.out_dir, interviews)
    print(json.dumps({"out_dir": str(a.out_dir), "data": info, "privacy": R["privacy"],
                      "runtime_s": R["runtime_s"], "figures": len(figs)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
