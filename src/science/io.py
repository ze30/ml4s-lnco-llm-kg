"""Loading canonical LLM KGs and (optionally) transcripts into participant-level tables.

Kept free of `src.config` / torch imports so it runs on a plain scientific Python env.
Mirrors (and cross-checks) the conventions of the existing pipeline:
- `src.text.sentiment._interview_type` / `src.analysis.llm_kg_analysis._trial_order`
- `src.analysis.lnco_insights.load_primary_sessions` (largest file per VM x condition)
Here the primary session is chosen by FILENAME (`VMxx-[12]-(Sync|Async).WAV`), not by the
number of extracted relations, so selection never depends on the outcome.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from itertools import groupby
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from typing import Any

from src.science.lexicon import (CONSTRUCTS, classify_stimulus, constructs_in, constructs_in_free_text,
                                 CAUSAL_PREDICATES, qualifier_phase)

FILENAME_RE = re.compile(r"^(?P<vm>VM\d+)-(?P<order>[12])-(?P<cond>Sync|Async)(?P<suffix>[^.]*)", re.I)
TRANSCRIPT_RE = re.compile(r"^(?P<audio>.+\.wav)\.(?P<speaker>SPEAKER_\d+|UNKNOWN)\.transcription\.json$", re.I)
HYPOTHESES_DIR = Path("data/results/science/hypotheses")


def write_hypothesis_aggregate(filename: str, payload: str) -> None:
    """Publish a caller-built aggregate atomically after checking for identifiers."""
    if Path(filename).name != filename or re.search(r"VM\d+", payload, re.I):
        raise ValueError("Aggregate rejected by the privacy check")
    directory = HYPOTHESES_DIR.absolute()
    if directory.resolve() != directory:
        raise ValueError("Aggregate directory cannot redirect outside its configured location")
    directory.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=directory,
                                delete=False) as output:
            temporary = Path(output.name)
            output.write(payload)
        temporary.replace(directory / filename)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

NEGATION_MIRROR = {"synchrony_perceived": "mismatch_detected", "mismatch_detected": "synchrony_perceived"}


@dataclass
class Interview:
    vm: str
    filename: str
    condition: str
    period: int
    fragment: bool
    n_relations: int
    n_participant_segments: int
    duration_s: float
    relations: list[dict[str, Any]] = field(default_factory=list)
    affirmed: dict[str, int] = field(default_factory=dict)
    negated: dict[str, int] = field(default_factory=dict)
    hypothetical: dict[str, int] = field(default_factory=dict)
    first_affirmed_t: dict[str, float] = field(default_factory=dict)
    first_any_t: dict[str, float] = field(default_factory=dict)
    phases: dict[str, list[str]] = field(default_factory=dict)
    attributions: list[dict[str, Any]] = field(default_factory=list)
    probe_t: dict[str, float] = field(default_factory=dict)
    has_transcript: bool = False


def parse_filename(name: str) -> dict[str, Any] | None:
    m = FILENAME_RE.match(Path(name).name)
    if not m:
        return None
    cond = "Async" if m.group("cond").lower() == "async" else "Sync"
    return {"vm": m.group("vm").upper(), "period": int(m.group("order")), "condition": cond,
            "fragment": bool(m.group("suffix").strip("-_ "))}


def _rel_start(rel: dict[str, Any]) -> float | None:
    ev = rel.get("evidence") or []
    starts = [e.get("start") for e in ev if isinstance(e.get("start"), (int, float))]
    return float(min(starts)) if starts else None


def _derive(iv: Interview) -> None:
    aff, neg, hyp = defaultdict(int), defaultdict(int), defaultdict(int)
    first_aff, first_any, phases = {}, {}, defaultdict(list)
    for rel in iv.relations:
        subj = str(rel.get("subject", "")).strip().lower()
        pred, obj = str(rel.get("predicate", "")), str(rel.get("object", ""))
        pol = rel.get("polarity", "affirmed")
        mod = rel.get("modality", "stated")
        t = _rel_start(rel)
        stim = classify_stimulus(subj)
        hits = constructs_in(pred, obj)
        if subj != "participant":
            iv.attributions.append({
                "stimulus": stim, "constructs": hits, "polarity": pol, "modality": mod,
                "causal": bool(CAUSAL_PREDICATES.search(pred.strip().lower())),
            })
            if not hits:
                continue
        for c in hits:
            target, p_eff = c, pol
            if pol == "negated" and c in NEGATION_MIRROR and mod == "stated":
                target, p_eff = NEGATION_MIRROR[c], "affirmed"
            if t is not None:
                first_any[target] = min(first_any.get(target, t), t)
            if mod == "hypothetical":
                hyp[target] += 1
                continue
            if p_eff == "negated":
                neg[target] += 1
            else:
                aff[target] += 1
                if t is not None:
                    first_aff[target] = min(first_aff.get(target, t), t)
                ph = qualifier_phase(rel.get("qualifier"))
                if ph:
                    phases[target].append(ph)
    iv.affirmed, iv.negated, iv.hypothetical = dict(aff), dict(neg), dict(hyp)
    iv.first_affirmed_t, iv.first_any_t, iv.phases = first_aff, first_any, dict(phases)


def _load_probes(iv: Interview, transcripts_dir: Path) -> None:
    """First time the interviewer's own turns mention each construct (polarity-free)."""
    vm_dir = transcripts_dir / iv.vm
    if not vm_dir.is_dir():
        return
    audio = Path(iv.filename).name
    speakers: dict[str, dict] = {}
    for path in vm_dir.glob("*.transcription.json"):
        m = TRANSCRIPT_RE.match(path.name)
        if m and m.group("audio").lower() == audio.lower():
            try:
                speakers[m.group("speaker")] = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
    labelled = {s: t for s, t in speakers.items() if s.upper().startswith("SPEAKER_")}
    if len(labelled) < 2:
        return

    def first_start(t):
        st = [s["start"] for s in t.get("segments", []) if isinstance(s.get("start"), (int, float))]
        return min(st) if st else float("inf")

    def total(t):
        return sum(s.get("end", 0) - s.get("start", 0) for s in t.get("segments", []))

    interviewer = min(labelled, key=lambda s: first_start(labelled[s]))
    others = [s for s in labelled if s != interviewer]
    participant = max(others, key=lambda s: total(labelled[s]))
    timeline = []
    for spk in (interviewer, participant):
        for seg in labelled[spk].get("segments", []):
            if isinstance(seg.get("text"), str) and isinstance(seg.get("start"), (int, float)):
                timeline.append((float(seg["start"]), spk, seg["text"]))
    timeline.sort()
    probes: dict[str, float] = {}
    for spk, turn in groupby(timeline, key=lambda x: x[1]):
        turn = list(turn)
        if spk != interviewer:
            continue
        for c in constructs_in_free_text(" ".join(x[2] for x in turn)):
            probes.setdefault(c, turn[0][0])
    iv.probe_t = probes
    iv.has_transcript = True
    ends = [float(s.get("end", 0)) for s in labelled[participant].get("segments", [])]
    if ends:
        iv.duration_s = max(iv.duration_s, max(ends))


def load_interviews(kg_dir: Path, transcripts_dir: Path | None = None) -> tuple[list[Interview], dict[str, Any]]:
    files = sorted(kg_dir.glob("*/*.llm-kg.json"))
    if not files:
        raise FileNotFoundError(f"No canonical .llm-kg.json files under {kg_dir}")
    all_iv: list[Interview] = []
    unparsed = []
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        fname = data.get("filename", path.name)
        meta = parse_filename(fname)
        if meta is None:
            unparsed.append(fname)
            continue
        if data.get("interview_type") not in (None, meta["condition"]):
            raise ValueError("A knowledge graph's interview_type does not match its filename condition")
        rels = data.get("relations", [])
        dur = max((e.get("end", 0.0) for r in rels for e in (r.get("evidence") or [])), default=0.0)
        iv = Interview(vm=path.parent.name.upper(), filename=fname, condition=meta["condition"],
                       period=meta["period"], fragment=meta["fragment"], n_relations=len(rels),
                       n_participant_segments=int(data.get("n_participant_segments") or 0),
                       duration_s=float(dur), relations=rels)
        _derive(iv)
        if transcripts_dir is not None:
            _load_probes(iv, transcripts_dir)
        all_iv.append(iv)

    grouped: dict[tuple[str, str], list[Interview]] = defaultdict(list)
    for iv in all_iv:
        grouped[(iv.vm, iv.condition)].append(iv)
    primary, notes = [], []
    for key, cands in sorted(grouped.items()):
        main = [c for c in cands if not c.fragment] or cands
        main.sort(key=lambda c: c.n_relations, reverse=True)
        primary.append(main[0])
        largest = max(cands, key=lambda c: c.n_relations)
        if largest is not main[0]:
            notes.append(f"{key}: filename rule and relation-count rule disagree")
    by_vm = defaultdict(dict)
    for iv in primary:
        by_vm[iv.vm][iv.condition] = iv
    paired = []
    design_errors = []
    for vm, d in sorted(by_vm.items()):
        if "Sync" in d and "Async" in d:
            if d["Sync"].period == d["Async"].period:
                design_errors.append("a participant has both sessions labelled with the same period")
                continue
            paired += [d["Sync"], d["Async"]]
    info = {
        "n_files": len(files), "n_parsed": len(all_iv), "unparsed_filenames": len(unparsed),
        "n_primary": len(primary), "n_paired_participants": len(paired) // 2,
        "n_fragments_dropped": sum(1 for iv in all_iv if iv.fragment and iv not in primary),
        "selection_rule_disagreements": len(notes), "design_errors": design_errors,
        "transcripts_found": sum(iv.has_transcript for iv in paired),
    }
    return paired, info


def participant_table(interviews: list[Interview]):
    """Long table: one row per (participant, condition, construct). Identifiers stay local."""
    import pandas as pd
    rows = []
    for iv in interviews:
        for c in CONSTRUCTS:
            k = c.key
            a, n, h = iv.affirmed.get(k, 0), iv.negated.get(k, 0), iv.hypothetical.get(k, 0)
            probe = iv.probe_t.get(k)
            fa = iv.first_affirmed_t.get(k)
            rows.append({
                "vm": iv.vm, "condition": iv.condition, "period": iv.period, "construct": k,
                "affirmed": int(a > 0), "n_affirmed": a, "n_negated": n, "n_hypothetical": h,
                "mentioned": int(a + n + h > 0), "negated_only": int(a == 0 and n > 0),
                "hypothetical_only": int(a == 0 and n == 0 and h > 0),
                "probed": (int(probe is not None) if iv.has_transcript else None),
                "spontaneous_affirmed": (int(a > 0 and (probe is None or (fa is not None and fa < probe)))
                                         if iv.has_transcript else None),
                "n_segments": iv.n_participant_segments, "n_relations": iv.n_relations,
            })
    return pd.DataFrame(rows)
