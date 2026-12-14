"""FICTIONAL cohort generator used only to test src.science (never a source of results).

Plants known effects so the pipeline can be checked for recovery and for false positives:
- mismatch_detected: Sync 10% vs Async 60%      (large, should be detected)
- floating:          Sync 55% vs Async 30%      (moderate, may or may not reach p<.05 at n=38)
- calm:              Sync 70% vs Async 70%      (null)
- everything else:   same rate in both conditions (null)
- a latent trait "dissociative" in 35% of participants raising disembodiment/self-location/
  floating/unreality in BOTH sessions (a real, condition-independent profile).
- interviewer probes calm in 80% of interviews, floating in 50% (balanced across conditions).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

PHRASES = {
    "mismatch_detected": [("participant", "notice", "delay"), ("visual motion", "be", "out of sync")],
    "synchrony_perceived": [("participant", "feel", "in sync")],
    "floating": [("participant", "feel", "floating"), ("platform motion", "cause", "floating")],
    "disembodiment": [("participant", "feel", "out of body")],
    "self_location_shift": [("participant", "be", "above the lake")],
    "calm": [("participant", "feel", "calm"), ("narrator voice", "help", "relaxation")],
    "anxiety_discomfort": [("participant", "feel", "anxious")],
    "unreality": [("participant", "feel", "dreamlike")],
    "motion_felt": [("participant", "feel", "rocking motion")],
    "heaviness": [("participant", "feel", "heavy legs")],
    "focus_absorption": [("participant", "focus", "breathing")],
    "mind_wandering": [("participant", "get", "distracted")],
    "drowsiness": [("participant", "feel", "sleepy")],
    "dizziness_nausea": [("participant", "feel", "dizzy")],
}
RATES = {  # (sync, async) base probabilities of an affirmed mention
    "mismatch_detected": (0.10, 0.60), "synchrony_perceived": (0.40, 0.10), "floating": (0.55, 0.30),
    "disembodiment": (0.10, 0.10), "self_location_shift": (0.08, 0.08), "calm": (0.70, 0.70),
    "anxiety_discomfort": (0.25, 0.25), "unreality": (0.10, 0.10), "motion_felt": (0.95, 0.95),
    "heaviness": (0.35, 0.35), "focus_absorption": (0.45, 0.45), "mind_wandering": (0.30, 0.30),
    "drowsiness": (0.25, 0.25), "dizziness_nausea": (0.12, 0.12),
}
TRAIT = {"disembodiment": 0.55, "self_location_shift": 0.45, "floating": 0.25, "unreality": 0.45}
PROBES = {"calm": ("Did you feel calm or relaxed?", 0.8), "floating": ("Did you feel any floating?", 0.5)}


def generate(out_dir: Path, n: int = 38, seed: int = 7) -> None:
    rng = np.random.default_rng(seed)
    kg_dir, tr_dir = out_dir / "kg", out_dir / "transcriptions"
    for i in range(n):
        vm = f"VM{i + 50:02d}"
        sync_first = i < 21
        trait = rng.random() < 0.35
        for cond in ("Sync", "Async"):
            period = 1 if (cond == "Sync") == sync_first else 2
            fname = f"{vm}-{period}-{cond}.WAV"
            n_seg = int(rng.integers(40, 160))
            rels, t = [], 30.0
            probe_times = {}
            for key, (text, pr) in PROBES.items():
                if rng.random() < pr:
                    probe_times[key] = float(rng.uniform(60, 400))
            for key, (ps, pa) in RATES.items():
                p = ps if cond == "Sync" else pa
                if trait and key in TRAIT:
                    p = min(0.95, p + TRAIT[key])
                p = min(0.97, p * (0.8 + 0.4 * n_seg / 100))  # verbosity effect
                if rng.random() < p:
                    s, pr_, o = PHRASES[key][int(rng.integers(len(PHRASES[key])))]
                    t += float(rng.uniform(5, 40))
                    rels.append({"subject": s, "predicate": pr_, "object": o, "polarity": "affirmed",
                                 "modality": "stated", "qualifier": None, "category": "other", "mention_count": 1,
                                 "evidence": [{"segment_id": "SPEAKER_01:0", "speaker": "SPEAKER_01",
                                               "start": t, "end": t + 3, "quote": "fictional"}]})
                elif key in probe_times and rng.random() < 0.6:
                    s, pr_, o = PHRASES[key][0]
                    rels.append({"subject": s, "predicate": pr_, "object": o, "polarity": "negated",
                                 "modality": "stated", "qualifier": None, "category": "other", "mention_count": 1,
                                 "evidence": [{"segment_id": "SPEAKER_01:1", "speaker": "SPEAKER_01",
                                               "start": probe_times[key] + 2, "end": probe_times[key] + 4,
                                               "quote": "fictional"}]})
            for _ in range(int(n_seg * 0.5)):  # filler relations (length)
                rels.append({"subject": "participant", "predicate": "see", "object": "lake", "polarity": "affirmed",
                             "modality": "stated", "qualifier": None, "category": "visual_environment",
                             "mention_count": 1, "evidence": [{"segment_id": "SPEAKER_01:2", "speaker": "SPEAKER_01",
                                                               "start": 10.0, "end": 12.0, "quote": "fictional"}]})
            d = kg_dir / vm
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{fname}.llm-kg.json").write_text(json.dumps({
                "schema_version": 2, "filename": fname, "interview_type": cond, "participant": "SPEAKER_01",
                "interviewer": "SPEAKER_00", "n_participant_segments": n_seg, "relations": rels}), encoding="utf-8")
            td = tr_dir / vm
            td.mkdir(parents=True, exist_ok=True)
            itv = [{"start": 0.0, "end": 2.0, "text": "Hello, how was it?"}] + [
                {"start": tt, "end": tt + 2, "text": PROBES[k][0]} for k, tt in probe_times.items()]
            par = [{"start": 3.0, "end": 900.0, "text": "fictional answer"}]
            (td / f"{fname}.SPEAKER_00.transcription.json").write_text(json.dumps({"segments": itv}), encoding="utf-8")
            (td / f"{fname}.SPEAKER_01.transcription.json").write_text(json.dumps({"segments": par}), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    generate(a.out_dir, seed=a.seed)
    print(f"Fictional cohort written to {a.out_dir}")
