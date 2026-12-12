"""LNCO-specific causal and polarity-aware OBE insights from canonicalized LLM KGs.

Produces two aggregate analyses over the 38 paired participants (76 primary sessions):
1. Cohort-wide stimulus -> experience causal map across non-participant edges
   (`subject != "participant"`), overall and contrasted between Sync and Async.
2. Polarity-aware OBE construct summary comparing explicit affirmation vs negation
   against negation-blind `Text2AMR2FRED` participant coverage across the exact same
   38 participants.

Writes strictly aggregate tables, JSON summaries, and figures (never raw quotes).

Usage:
  .venv/bin/python -m src.analysis.lnco_insights
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import ttest_rel, wilcoxon

from src.config import config, logger
from src.text.opinions import CONCEPT_STOPLIST, FRED_DOMAIN, PROPBANK_MARK, _concept_lemma

STIMULUS_TAXONOMY = [
    ("platform_motion", "Platform / motion",
     re.compile(r"\b(platform|bed|chair|table|motor|floor|movement|motion|moving|move|vibrat\w*|shak\w*|rocking|oscillat\w*|swing\w*|tilt\w*|up and down|sync\w*|async\w*|mismatch\w*|speed|rhythm)\b", re.I)),
    ("audio_voice", "Audio / narrator voice",
     re.compile(r"\b(voice|narrator|guide|guidance|instruction\w*|audio|sound\w*|music|speaker|talking|speaking|speech|tone|headphone\w*|prompt\w*|recording|ambient|noise|word\w*)\b", re.I)),
    ("breathing_meditation", "Breathing / meditation",
     re.compile(r"\b(breath\w*|meditat\w*|exercise\w*|relaxation|counting|practice|technique|silence|pause|mindful\w*)\b", re.I)),
    ("visual_scene", "Visual VR scene",
     re.compile(r"\b(lake|water|lotus\w*|flower\w*|blossom\w*|rock\w*|stone\w*|nature|environment|scene|scenery|visual\w*|view\w*|perspective|horizon|sun|light\w*|color\w*|mountain\w*|tree\w*|sky|wave\w*|vr|virtual|headset|goggle\w*|screen|image\w*|world|surrounding\w*)\b", re.I)),
    ("avatar_body_3pp", "Avatar / 3PP body",
     re.compile(r"\b(body|avatar|mirror|reflection|third person|3pp|first person|1pp|self|back|leg\w*|arm\w*|hand\w*|head|eye\w*|feet|foot|shoulder\w*|posture|sitting|figure|silhouette|position)\b", re.I)),
    ("session_context", "Session / trial context",
     re.compile(r"\b(trial|session|experience|experiment\w*|interviewer|first|second|time|start|beginning|end|phase|transition|change|difference)\b", re.I)),
]

OUTCOME_TAXONOMY = [
    ("disembodiment_3pp", "Disembodiment / 3PP",
     re.compile(r"\b(disconnect\w*|detach\w*|separat\w*|outside\s+(?:the\s+)?body|out of body|obe|third person|3pp|above|behind|watch\w*\s+(?:self|body|participant)|observ\w*|two self|split|alien|unreal|disembod\w*|far away|mirror)\b", re.I)),
    ("floating_lightness", "Floating / lightness",
     re.compile(r"\b(float\w*|lighter|lightness|light\s+weight\w*|weightless\w*|levitat\w*|fly|flying|lift\w*|ris\w*|upward|hover\w*|buoyant|drift\w*)\b", re.I)),
    ("discomfort_mismatch", "Discomfort / mismatch",
     re.compile(r"\b(weird\w*|strange\w*|uncomfortable|discomfort|dizz\w*|nause\w*|sick\w*|confus\w*|distract\w*|annoy\w*|disturb\w*|tens\w*|anxious|anxiety|scare\w*|fear\w*|afraid|stress\w*|jarring|mismatch\w*|out of sync|async\w*|awkward|interrupt\w*|bored|boring|frustrat\w*|unpleasant|hard\s+to|difficult\w*|pain\w*|disorient\w*|bad|worse|unnatural|mechanical)\b", re.I)),
    ("calm_relaxation", "Calm / relaxation",
     re.compile(r"\b(calm\w*|relax\w*|peace\w*|at ease|ease|comfortable|comfort|pleasant|nice|good|safe|serene|smooth|gentle|sooth\w*|restful|happy|joy\w*|positive|better|fine|okay|sleepy|drowsy|trance|enjoy\w*|like\w*|cool|interesting)\b", re.I)),
    ("focus_meditation", "Focus / meditation",
     re.compile(r"\b(focus\w*|attention|concentrat\w*|mindful\w*|immers\w*|meditat\w*|thought\w*|mind|aware\w*|present|flow|engag\w*|follow\w*|clear\w*|empty|stillness|let\s+go|sleep|close\s+eyes)\b", re.I)),
    ("embodiment_motion", "Embodiment / motion",
     re.compile(r"\b(connect\w*|embod\w*|inside\s+(?:the\s+)?body|grounded|anchor\w*|own body|control\w*|in sync|synchron\w*|match\w*|heavier|heavy|weight|numb\w*|warm\w*|cold\w*|tingl\w*|mov\w*|motion|vibrat\w*|shak\w*|up and down|sensation\w*|body|breath\w*|physical|real)\b", re.I)),
]

OBE_CONSTRUCTS = [
    ("floating_lightness", "Floating / lightness",
     re.compile(r"\b(float\w*|lighter|lightness|light\s+weight\w*|weightless\w*|levitat\w*|fly|flying|hover\w*|buoyant)\b", re.I), None),
    ("disembodiment_3pp", "Disembodiment / 3PP shift",
     re.compile(r"\b(disconnect\w*|detach\w*|separat\w*|outside\s+(?:the\s+)?body|out of body|obe|third person|3pp|above|behind|two self|split|disembod\w*|body front|outside|mirror)\b", re.I), None),
    ("embodiment_connection", "Embodiment / connection",
     re.compile(r"\b(connect\w*|embod\w*|inside\s+(?:the\s+)?body|ground\w*|anchor\w*|own body|immers\w*|in\s+sync|synchron\w*)\b", re.I),
     re.compile(r"\b(disconnect\w*|not\s+connect\w*|outside|async\w*)\b", re.I)),
    ("vestibular_motion", "Vestibular motion",
     re.compile(r"\b(movement|moving|motion|up and down|vibrat\w*|shak\w*|rocking|oscillat\w*|swing\w*|tilt\w*|bed movement|platform moving|body moving)\b", re.I), None),
    ("calm_positive", "Calm / positive affect",
     re.compile(r"\b(relax\w*|calm\w*|peace\w*|at ease|comfortable|pleasant|happy|good|nice|fine|okay|sooth\w*|safe|serene|better|cool|enjoy\w*)\b", re.I),
     re.compile(r"\b(uncomfortable|unpleasant|not\s+good)\b", re.I)),
    ("discomfort_negative", "Discomfort / negative affect",
     re.compile(r"\b(weird\w*|strange\w*|uncomfortable|discomfort|scare\w*|afraid|fear|bore\w*|confus\w*|dizz\w*|nause\w*|anxious|anxiety|tense|tension|stress\w*|annoy\w*|distract\w*|unpleasant|awkward|mechanical)\b", re.I), None),
    ("heaviness_somatic", "Heaviness / numbness / thermal",
     re.compile(r"\b(heavier|heavy|heaviness|numb\w*|cold\w*|warmer|warm\w*|heat|tingl\w*|stiff\w*|sweat\w*|pressure|sinking)\b", re.I), None),
    ("meditation_cognition", "Meditation / focus / sleepiness",
     re.compile(r"\b(meditat\w*|focus\w*|attention|concentrat\w*|thought\w*|mind|present|sleepy|sleep|drowsy|breath\w*|mindful\w*|trance)\b", re.I), None),
]


def _norm_base(name: str) -> str:
    for suf in (".llm-kg.json", ".kg.json", ".ttl"):
        if name.endswith(suf):
            name = name[:-len(suf)]
    return name.split(".")[0]


def load_primary_sessions(input_dir: Path) -> tuple[list[tuple[Path, dict[str, Any]]], list[str]]:
    """Keep the primary (largest) recording per (vm, condition) so paired stats are 1-to-1."""
    files = sorted(input_dir.glob("*/*.llm-kg.json"))
    if not files:
        raise FileNotFoundError(f"No .llm-kg.json files found under {input_dir}")

    grouped: dict[tuple[str, str], list[tuple[Path, dict[str, Any]]]] = defaultdict(list)
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        grouped[(path.parent.name, data.get("interview_type", "Unknown"))].append((path, data))

    primary, dropped = [], []
    for key in sorted(grouped):
        cands = sorted(grouped[key], key=lambda x: (len(x[1].get("relations", [])), x[0].name), reverse=True)
        primary.append(cands[0])
        for p, d in cands[1:]:
            dropped.append(f"{p.parent.name}/{d.get('filename', p.name)} ({len(d.get('relations', []))} rels)")
    return primary, dropped


def _load_amr_construct_vms(amr_dir: Path, sessions: list[tuple[Path, dict[str, Any]]]) -> dict[str, int]:
    """Count participants mentioning each OBE construct in the matched `Text2AMR2FRED` `.ttl` graphs."""
    if not amr_dir.exists():
        return {}
    from rdflib import Graph

    amr_by_key = {(p.parent.name, _norm_base(p.name)): p for p in amr_dir.glob("*/*.ttl")}
    construct_vms: dict[str, set[str]] = defaultdict(set)

    for jpath, data in sessions:
        vm = jpath.parent.name
        ttl = amr_by_key.get((vm, _norm_base(data.get("filename", jpath.name))))
        if ttl is None:
            continue
        g = Graph()
        g.parse(str(ttl), format="turtle")
        lemmas = set()
        for (cls,) in g.query("""
            PREFIX ia: <http://interview-analysis.local/ontology#>
            SELECT ?cls WHERE { ?ind ia:fromUtterance ?u ; a ?cls . }
        """):
            cs = str(cls)
            if PROPBANK_MARK not in cs and not cs.startswith(FRED_DOMAIN):
                continue
            lm = _concept_lemma(cs)
            if lm and lm not in CONCEPT_STOPLIST:
                lemmas.add(lm)

        for key, _, pat, excl in OBE_CONSTRUCTS:
            if any(pat.search(lm) and not (excl and excl.search(lm)) for lm in lemmas):
                construct_vms[key].add(vm)

    return {k: len(construct_vms[k]) for k, _, _, _ in OBE_CONSTRUCTS}


def _classify_stimulus(subj: str) -> str:
    return next((k for k, _, pat in STIMULUS_TAXONOMY if pat.search(subj)), "other_stimulus")


def _classify_outcome(pred: str, obj: str, cat: str | None) -> str:
    text = f"{pred} {obj}".strip()
    hit = next((k for k, _, pat in OUTCOME_TAXONOMY if pat.search(text)), None)
    if hit:
        return hit
    return {
        "affect_emotion": "calm_relaxation",
        "cognition_meditation": "focus_meditation",
        "bodily_self": "embodiment_motion",
        "vestibular_motion": "embodiment_motion",
    }.get(cat or "", "other_outcome")


def _build_causal_map(sessions: list[tuple[Path, dict[str, Any]]]) -> dict[str, Any]:
    stim_labels = {**{k: lbl for k, lbl, _ in STIMULUS_TAXONOMY}, "other_stimulus": "Other stimulus"}
    out_labels = {**{k: lbl for k, lbl, _ in OUTCOME_TAXONOMY}, "other_outcome": "Other outcome"}
    total = non_star = aff_tot = neg_tot = hyp_tot = mapped_both = 0
    cell_aff, cell_neg, cell_sync, cell_async, preds = Counter(), Counter(), Counter(), Counter(), Counter()
    cell_vms: dict[tuple[str, str], set[str]] = defaultdict(set)

    for path, data in sessions:
        vm, cond = path.parent.name, data.get("interview_type", "Unknown")
        for rel in data.get("relations", []):
            total += 1
            subj = rel.get("subject", "").strip().lower()
            if subj == "participant":
                continue
            non_star += 1
            pred, obj = rel.get("predicate", "").strip().lower(), rel.get("object", "").strip().lower()
            pol, mod = rel.get("polarity", "affirmed"), rel.get("modality", "stated")
            preds[pred] += 1
            if mod == "hypothetical":
                hyp_tot += 1
            s_cat, o_cat = _classify_stimulus(subj), _classify_outcome(pred, obj, rel.get("category"))
            if s_cat != "other_stimulus" and o_cat != "other_outcome":
                mapped_both += 1
            pair = (s_cat, o_cat)
            if pol == "negated":
                neg_tot += 1
                cell_neg[pair] += 1
            else:
                aff_tot += 1
                cell_aff[pair] += 1
                cell_vms[pair].add(vm)
                if cond == "Sync":
                    cell_sync[pair] += 1
                elif cond == "Async":
                    cell_async[pair] += 1

    pathways = []
    for (s_cat, o_cat) in set(cell_aff) | set(cell_neg):
        pathways.append({
            "stimulus": s_cat, "stimulus_label": stim_labels[s_cat],
            "outcome": o_cat, "outcome_label": out_labels[o_cat],
            "affirmed_edges": cell_aff[(s_cat, o_cat)], "negated_edges": cell_neg[(s_cat, o_cat)],
            "n_participants_affirmed": len(cell_vms[(s_cat, o_cat)]),
            "sync_affirmed_edges": cell_sync[(s_cat, o_cat)], "async_affirmed_edges": cell_async[(s_cat, o_cat)],
        })
    pathways.sort(key=lambda r: (r["n_participants_affirmed"], r["affirmed_edges"]), reverse=True)
    return {
        "total_edges": total, "non_star_edges": non_star,
        "non_star_share": round(non_star / total, 4) if total else 0.0,
        "non_star_affirmed": aff_tot, "non_star_negated": neg_tot, "non_star_hypothetical": hyp_tot,
        "taxonomy_both_mapped_rate": round(mapped_both / non_star, 4) if non_star else 0.0,
        "top_causal_predicates": [{"predicate": p, "count": c} for p, c in preds.most_common(10)],
        "pathways": pathways,
        "stim_keys": [k for k, _, _ in STIMULUS_TAXONOMY], "out_keys": [k for k, _, _ in OUTCOME_TAXONOMY],
        "stim_labels": stim_labels, "out_labels": out_labels,
    }


def _paired_dz_p(xs: list[float], ys: list[float]) -> tuple[float, float]:
    diff = np.asarray(xs, dtype=float) - np.asarray(ys, dtype=float)
    sd = float(diff.std(ddof=1)) if len(diff) > 1 else 0.0
    dz = float(diff.mean() / sd) if sd > 1e-12 else 0.0
    if np.allclose(diff, 0.0):
        return round(dz, 4), 1.0
    try:
        _, wp = wilcoxon(diff, zero_method="wilcox")
    except ValueError:
        _, wp = ttest_rel(xs, ys)
    return round(dz, 4), round(float(wp), 6) if np.isfinite(wp) else 1.0


def _build_obe_constructs(
    sessions: list[tuple[Path, dict[str, Any]]], amr_vms_by_construct: dict[str, int]
) -> list[dict[str, Any]]:
    by_vm: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for path, data in sessions:
        cond = data.get("interview_type", "Unknown")
        if cond in ("Sync", "Async"):
            by_vm[path.parent.name][cond] = data
    paired_vms = sorted(vm for vm, d in by_vm.items() if "Sync" in d and "Async" in d)

    out = []
    for key, label, pat, excl in OBE_CONSTRUCTS:
        n_aff = n_neg = sync_aff = sync_neg = async_aff = async_neg = 0
        vms_aff, vms_neg, sync_vms, async_vms = set(), set(), set(), set()
        s_net, a_net, s_blind, a_blind = [], [], [], []

        for vm in paired_vms:
            rates = {}
            for cond in ("Sync", "Async"):
                rels = by_vm[vm][cond].get("relations", [])
                n_rel = len(rels)
                ca = cn = 0
                for r in rels:
                    text = f"{r.get('predicate', '')} {r.get('object', '')}".strip()
                    if not pat.search(text) or (excl and excl.search(text)):
                        continue
                    if r.get("polarity", "affirmed") == "negated":
                        cn += 1
                        vms_neg.add(vm)
                    else:
                        ca += 1
                        vms_aff.add(vm)
                        (sync_vms if cond == "Sync" else async_vms).add(vm)
                n_aff += ca
                n_neg += cn
                if cond == "Sync":
                    sync_aff += ca
                    sync_neg += cn
                else:
                    async_aff += ca
                    async_neg += cn
                rates[cond] = ((ca - cn) / n_rel if n_rel else 0.0, (ca + cn) / n_rel if n_rel else 0.0)
            s_net.append(rates["Sync"][0])
            a_net.append(rates["Async"][0])
            s_blind.append(rates["Sync"][1])
            a_blind.append(rates["Async"][1])

        total = n_aff + n_neg
        only_neg = vms_neg - vms_aff
        pol_dz, pol_p = _paired_dz_p(s_net, a_net)
        bld_dz, bld_p = _paired_dz_p(s_blind, a_blind)
        out.append({
            "construct": key, "label": label,
            "total_mentions": total, "affirmed_mentions": n_aff, "negated_mentions": n_neg,
            "negation_share": round(n_neg / total, 4) if total else 0.0,
            "amr_vms_any": amr_vms_by_construct.get(key),
            "llm_vms_any": len(vms_aff | vms_neg),
            "llm_vms_affirmed": len(vms_aff),
            "llm_vms_only_negated": len(only_neg),
            "false_positive_vm_inflation": round(len(only_neg) / len(vms_aff), 4) if vms_aff else 0.0,
            "sync_vms_affirmed": len(sync_vms), "async_vms_affirmed": len(async_vms),
            "sync_affirmed_mentions": sync_aff, "sync_negated_mentions": sync_neg,
            "async_affirmed_mentions": async_aff, "async_negated_mentions": async_neg,
            "polarity_aware_dz": pol_dz, "polarity_aware_wilcoxon_p": pol_p,
            "negation_blind_dz": bld_dz, "negation_blind_wilcoxon_p": bld_p,
        })
    out.sort(key=lambda r: r["total_mentions"], reverse=True)
    return out


def _plot_causal_map(causal: dict[str, Any], out_path: Path) -> None:
    s_keys, o_keys = causal["stim_keys"], causal["out_keys"]
    s_lbl, o_lbl = causal["stim_labels"], causal["out_labels"]
    lookup = {(p["stimulus"], p["outcome"]): p for p in causal["pathways"]}
    M_vms = np.array([[lookup.get((s, o), {}).get("n_participants_affirmed", 0) for o in o_keys] for s in s_keys])
    M_edg = np.array([[lookup.get((s, o), {}).get("affirmed_edges", 0) for o in o_keys] for s in s_keys])

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), gridspec_kw={"width_ratios": [1.15, 1.0]})
    im = ax.imshow(M_vms, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(range(len(o_keys)))
    ax.set_xticklabels([o_lbl[o] for o in o_keys], rotation=28, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(s_keys)))
    ax.set_yticklabels([s_lbl[s] for s in s_keys], fontsize=8.5)
    vmax = max(1, int(M_vms.max()))
    for i in range(len(s_keys)):
        for j in range(len(o_keys)):
            if M_edg[i, j] > 0:
                unit = "VM" if M_vms[i, j] == 1 else "VMs"
                ax.text(j, i, f"{M_vms[i, j]} {unit}\n({M_edg[i, j]})", ha="center", va="center",
                        fontsize=7.5, color="white" if M_vms[i, j] >= 0.55 * vmax else "0.15")
    ax.set_title("Affirmed Stimulus → Experience Map\n(unique participants, edge count in parentheses)", fontsize=9.5)
    fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03, label="Participants (n / 38)")

    top = [p for p in causal["pathways"]
           if p["stimulus"] != "other_stimulus" and p["outcome"] != "other_outcome" and p["affirmed_edges"] >= 3][:8][::-1]
    if top:
        y = np.arange(len(top))
        h = 0.36
        sv = [p["sync_affirmed_edges"] for p in top]
        av = [p["async_affirmed_edges"] for p in top]
        ax2.barh(y + h / 2, sv, height=h, color="#2b6cb0", alpha=0.88, label="Sync")
        ax2.barh(y - h / 2, av, height=h, color="#c05621", alpha=0.88, label="Async")
        ax2.set_yticks(y)
        ax2.set_yticklabels([f"{p['stimulus_label']} →\n{p['outcome_label']}" for p in top], fontsize=8)
        ax2.set_xlabel("Affirmed causal edges across 38 paired participants")
        ax2.set_title("Top Causal Pathways: Sync vs Async", fontsize=9.5)
        ax2.grid(axis="x", alpha=0.25)
        ax2.legend(fontsize=8.5, loc="lower right")
        for yi, s_val, a_val in zip(y, sv, av):
            ax2.text(s_val + 0.4, yi + h / 2, str(s_val), va="center", fontsize=7.5, color="#2b6cb0")
            ax2.text(a_val + 0.4, yi - h / 2, str(a_val), va="center", fontsize=7.5, color="#c05621")
        ax2.set_xlim(0, max(sv + av) * 1.15)

    fig.suptitle(f"Cohort Causal Stimulus–Experience Structure ({causal['non_star_edges']} non-participant edges, 38 VMs)",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_obe_constructs(constructs: list[dict[str, Any]], out_path: Path) -> None:
    items = constructs[::-1]
    y = np.arange(len(items))
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.9), sharey=True)

    # Left: Affirmed vs Negated mentions in our LLM graphs.
    aff = [c["affirmed_mentions"] for c in items]
    neg = [c["negated_mentions"] for c in items]
    ax.barh(y, aff, color="#2f855a", alpha=0.88, label="Affirmed")
    ax.barh(y, neg, left=aff, color="#c53030", alpha=0.85, label="Negated")
    ax.set_yticks(y)
    ax.set_yticklabels([c["label"] for c in items], fontsize=8.5)
    ax.set_xlabel("Canonical LLM-KG assertions (38 paired participants)")
    ax.set_title("Affirmed vs Explicitly Negated Mentions\n(% = false positives when ignoring negation)", fontsize=9.5)
    ax.grid(axis="x", alpha=0.25)
    ax.legend(fontsize=8.2, loc="lower right")
    xmax = max(a + n for a, n in zip(aff, neg))
    for yi, a, n, c in zip(y, aff, neg, items):
        ax.text(a + n + xmax * 0.015, yi, f"{c['negation_share'] * 100:.0f}% neg", va="center", fontsize=8, color="#9b2c2c")
    ax.set_xlim(0, xmax * 1.2)

    # Right: Cross-extractor participant prevalence (AMR negation-blind vs LLM affirmed + negated-only).
    has_amr = all(c["amr_vms_any"] is not None for c in items)
    h = 0.36 if has_amr else 0.65
    if has_amr:
        amr_v = [c["amr_vms_any"] for c in items]
        ax2.barh(y + h / 2, amr_v, height=h, color="#718096", alpha=0.78, label="Text2AMR2FRED (negation-blind)")
        y_llm = y - h / 2
    else:
        y_llm = y
    v_aff = [c["llm_vms_affirmed"] for c in items]
    v_neg = [c["llm_vms_only_negated"] for c in items]
    ax2.barh(y_llm, v_aff, height=h, color="#2b6cb0", alpha=0.90, label="LLM Affirmed (≥1×)")
    ax2.barh(y_llm, v_neg, left=v_aff, height=h, color="#dd6b20", alpha=0.90, label="LLM Negated only (0× affirmed)")
    ax2.set_xlabel("Unique participants (out of 38)")
    ax2.set_title("Participant Prevalence: AMR vs Polarity-Aware LLM", fontsize=9.5)
    ax2.set_xlim(0, 47)
    ax2.axvline(38, color="0.55", ls=":", lw=1.0)
    ax2.grid(axis="x", alpha=0.25)
    ax2.legend(fontsize=7.8, loc="upper center", bbox_to_anchor=(0.48, -0.15), ncol=2, frameon=True)
    for yi, va, vn, c in zip(y, v_aff, v_neg, items):
        if has_amr:
            ax2.text(c["amr_vms_any"] + 0.5, yi + h / 2, str(c["amr_vms_any"]), va="center", fontsize=7.5, color="0.35")
        lbl = f"{va} (+{vn} neg)" if vn else str(va)
        ax2.text(va + vn + 0.5, y_llm[yi], lbl, va="center", fontsize=7.5, color="#1a365d")

    fig.suptitle("Polarity-Aware OBE Construct Breakdown Across LNCO Study 4", fontsize=11, fontweight="bold")
    fig.subplots_adjust(left=0.22, right=0.98, top=0.84, bottom=0.20, wspace=0.08)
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


def run_insights(input_dir: Path, amr_dir: Path, output_dir: Path) -> dict[str, Any]:
    sessions, dropped = load_primary_sessions(input_dir)
    causal = _build_causal_map(sessions)
    amr_vms = _load_amr_construct_vms(amr_dir, sessions)
    constructs = _build_obe_constructs(sessions, amr_vms)

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(causal["pathways"], output_dir / "causal_stimulus_experience.csv")
    _write_csv(constructs, output_dir / "obe_construct_polarity.csv")
    _plot_causal_map(causal, output_dir / "causal_stimulus_experience_map.png")
    _plot_obe_constructs(constructs, output_dir / "obe_construct_polarity.png")

    summary = {
        "input_dir": str(input_dir),
        "n_primary_sessions": len(sessions),
        "n_participants": len({p.parent.name for p, _ in sessions}),
        "dropped_split_fragments": dropped,
        "causal_summary": {k: v for k, v in causal.items() if k not in ("stim_keys", "out_keys", "stim_labels", "out_labels", "pathways")},
        "top_causal_pathways": causal["pathways"][:15],
        "obe_constructs": constructs,
    }
    (output_dir / "lnco_insights_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    logger.info(f"LNCO insights written to {output_dir}")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="LNCO causal map and polarity-aware OBE construct analysis.")
    parser.add_argument("--input-dir", type=Path, default=None)
    parser.add_argument("--amr-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    processed = Path(config.get("paths.processed_dir", "data/processed"))
    in_dir = args.input_dir or (processed / "knowledge_graph_llm_canonical")
    amr_dir = args.amr_dir or (processed / "knowledge_graph")
    out_dir = args.output_dir or (Path(config.get("paths.results_dir", "data/results")) / "lnco_insights")
    print(json.dumps(run_insights(in_dir, amr_dir, out_dir), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())