#!/usr/bin/env python3
"""Run KGGen locally via Ollama on a dialogue or diarized interview transcripts.

Enforces strict local-only networking via a Python socket audit hook restricted
to the configured local Ollama endpoint (default 127.0.0.1:11434). Self-contained
with respect to PyTorch so it can run inside a lightweight `.venv-kggen` venv.

Usage:
  .venv-kggen/bin/python -m scripts.run_kggen
  .venv-kggen/bin/python -m scripts.run_kggen --batch --vm VM05 VM11 VM18 VM24 VM42
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import redirect_stdout
from dataclasses import dataclass, replace
from importlib.metadata import version
from itertools import groupby
import json
import math
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile
import time
from urllib.parse import urlsplit

DEFAULT_BASE_URL = "http://127.0.0.1:11434/v1"
DEFAULT_MODEL = "gpt-oss:20b"
DEFAULT_MAX_TOKENS = 4096
DEFAULT_BLOCK_SEGMENTS = 4
BLOCK_CHARS = 2_400
CONTEXT_CHARS = 800
DEFAULT_CONTEXT = (
    "Post-VR meditation interview. Extract experiences, sensations, emotions, "
    "and causal relationships reported by the participant."
)

SYNTHETIC_EXAMPLE = {
    "question": "How did you feel during the VR meditation?",
    "response": (
        "I felt tense at first, and my legs felt heavy so I wasn't really floating. "
        "Then I relaxed when the narrator voice slowed down."
    ),
}

_TRANSCRIPT_RE = re.compile(
    r"^(?P<audio>.+\.wav)\.(?P<speaker>SPEAKER_\d+|UNKNOWN)\.transcription\.json$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Segment:
    id: str
    speaker: str
    start: float
    end: float
    text: str


def _load_local_config() -> dict:
    cfg_path = Path("configs/config.json")
    if cfg_path.exists():
        return json.loads(cfg_path.read_text(encoding="utf-8"))
    return {}


def _norm_vm(value: str) -> str:
    value = value.strip().upper()
    return f"VM{value}" if value.isdigit() else value


def _interview_type(audio_filename: str) -> str:
    name = audio_filename.lower()
    if "async" in name:
        return "Async"
    if "sync" in name:
        return "Sync"
    return "Unknown"


def _is_complete_output(path: Path) -> bool:
    """Return True only if an existing KGGen output parsed cleanly with zero failed blocks."""
    if not path.exists():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(data, dict) and data.get("blocks", 0) > 0 and data.get("failed_blocks", 0) == 0


def _save_json(payload: dict, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = None
    try:
        with NamedTemporaryFile(
            "w", encoding="utf-8", dir=destination.parent, delete=False, suffix=".tmp"
        ) as tmp:
            tmp_path = Path(tmp.name)
            json.dump(payload, tmp, ensure_ascii=False, indent=2)
            tmp.write("\n")
        tmp_path.replace(destination)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _group_speaker_transcriptions(vm_dir: Path) -> dict[str, dict[str, dict]]:
    interviews: dict[str, dict[str, dict]] = {}
    for path in sorted(vm_dir.glob("*.transcription.json")):
        if path.name.startswith("._"):
            continue
        match = _TRANSCRIPT_RE.match(path.name)
        if not match:
            continue
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        interviews.setdefault(match.group("audio"), {})[match.group("speaker")] = data
    return interviews


def _identify_participant(speakers: dict[str, dict]) -> tuple[str | None, str | None]:
    labelled = {s: t for s, t in speakers.items() if s.upper().startswith("SPEAKER_")}
    if len(labelled) < 2:
        return None, None

    def first_start(tr: dict) -> float:
        starts = [s["start"] for s in tr.get("segments", []) if "start" in s]
        return min(starts) if starts else float("inf")

    def total_speech(tr: dict) -> float:
        return sum(s.get("end", 0) - s.get("start", 0) for s in tr.get("segments", []))

    interviewer = min(labelled, key=lambda s: first_start(labelled[s]))
    others = [s for s in labelled if s != interviewer]
    participant = max(others, key=lambda s: total_speech(labelled[s]))
    return participant, interviewer


def _timeline(speakers: dict[str, dict]) -> tuple[list[Segment], str, str]:
    timeline: list[Segment] = []
    usable_speakers: dict[str, dict] = {}
    for speaker, transcript in speakers.items():
        segments = transcript.get("segments") if isinstance(transcript, dict) else None
        if not isinstance(segments, list):
            raise ValueError(f"{speaker}: expected a list of segments")
        usable = []
        for idx, seg in enumerate(segments):
            source_id = f"{speaker}:{idx}"
            if not isinstance(seg, dict) or not isinstance(seg.get("text"), str):
                raise ValueError(f"{source_id}: expected segment text")
            if not seg["text"].strip():
                continue
            start, end = seg.get("start"), seg.get("end")
            if any(type(v) not in (int, float) or not math.isfinite(v) for v in (start, end)) or not 0 <= start <= end:
                raise ValueError(f"{source_id}: invalid timestamps")
            timeline.append(Segment(source_id, speaker, float(start), float(end), seg["text"]))
            usable.append(seg)
        if usable:
            usable_speakers[speaker] = {"segments": usable}

    participant, interviewer = _identify_participant(usable_speakers)
    if participant is None or interviewer is None:
        raise ValueError("two labelled speakers with nonempty transcripts are required")
    timeline.sort(key=lambda s: (s.start, s.end, s.speaker))
    return timeline, participant, interviewer


def _split_turn(segments: list[Segment], block_segments: int = DEFAULT_BLOCK_SEGMENTS):
    block: list[Segment] = []
    size = 0
    for seg in segments:
        for offset in range(0, len(seg.text), BLOCK_CHARS):
            excerpt = seg.text[offset:offset + BLOCK_CHARS]
            if block and (size + len(excerpt) > BLOCK_CHARS or len(block) == block_segments):
                yield block
                block = []
                size = 0
            block.append(replace(seg, text=excerpt))
            size += len(excerpt)
    if block:
        yield block


def _participant_blocks(
    timeline: list[Segment],
    participant: str,
    interviewer: str,
    block_segments: int = DEFAULT_BLOCK_SEGMENTS,
):
    interviewer_context = ""
    for speaker, turn in groupby(timeline, key=lambda s: s.speaker):
        if speaker == interviewer:
            interviewer_context = " ".join(s.text for s in turn)[-CONTEXT_CHARS:]
        elif speaker == participant:
            previous = None
            for current in _split_turn(list(turn), block_segments=block_segments):
                yield interviewer_context, previous, current
                last = current[-1]
                previous = replace(last, text=last.text[-CONTEXT_CHARS:])


def _build_input_text(question: str, response: str, previous: str = "") -> str:
    parts = []
    if question:
        parts.append(f"Interviewer: {question}")
    if previous:
        parts.append(f"Participant (continued): {previous}")
    parts.append(f"Participant: {response}")
    return "\n".join(parts)


def _block_input_text(question: str, previous: Segment | None, current: list[Segment]) -> str:
    return _build_input_text(
        question,
        "\n".join(s.text for s in current),
        previous.text if previous else "",
    )


def _install_local_socket_guard(base_url: str) -> None:
    parsed = urlsplit(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    allowed_hosts = {host}
    if host in ("127.0.0.1", "localhost"):
        allowed_hosts |= {"127.0.0.1", "localhost", "::1"}

    def _guard(event, args):
        if event == "socket.connect" and len(args) >= 2 and isinstance(args[1], tuple):
            addr = args[1]
            if len(addr) >= 2 and (addr[0] not in allowed_hosts or addr[1] != port):
                raise PermissionError(
                    f"Blocked non-local socket connection to {addr[:2]}; only {host}:{port} is permitted."
                )

    sys.addaudithook(_guard)


def _create_kggen(
    parser: argparse.ArgumentParser,
    model: str,
    base_url: str,
    max_tokens: int,
    reasoning_effort: str | None,
):
    env_root = Path(sys.prefix)
    os.environ.setdefault("NLTK_DATA", str(env_root / "nltk_data"))
    os.environ.setdefault("DSPY_CACHEDIR", str(env_root / "kggen_cache"))
    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1,localhost"

    # DSPy 3.5 routes `ollama_chat/` through OpenAI-compatible `/v1/chat/completions`.
    ollama_base = base_url.rstrip("/")
    if not ollama_base.endswith("/v1"):
        ollama_base = f"{ollama_base}/v1"

    _install_local_socket_guard(ollama_base)

    with redirect_stdout(sys.stderr):
        import nltk

        try:
            nltk.data.find("tokenizers/punkt")
            nltk.data.find("tokenizers/punkt_tab")
        except LookupError:
            parser.error(
                "Missing NLTK punkt/punkt_tab resources in .venv-kggen/nltk_data. "
                "Run: .venv-kggen/bin/python -m nltk.downloader -d .venv-kggen/nltk_data punkt punkt_tab"
            )
        from kg_gen import KGGen

    init_kwargs: dict = {
        "model": f"ollama_chat/{model}",
        "api_base": ollama_base,
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    kggen = KGGen(**init_kwargs)
    kggen.lm.cache = False
    if reasoning_effort and reasoning_effort != "default":
        kggen.lm.kwargs["reasoning_effort"] = reasoning_effort
    return kggen


def _extract_block_triples(
    kggen, input_text: str, cluster: bool = False, context: str = DEFAULT_CONTEXT
) -> list[tuple[str, str, str]]:
    with redirect_stdout(sys.stderr):
        graph = kggen.generate(input_data=input_text, context=context, cluster=cluster)
    triples: list[tuple[str, str, str]] = []
    for item in graph.relations:
        if isinstance(item, (tuple, list)) and len(item) == 3:
            s, p, o = (str(x).strip() for x in item)
            if s and p and o:
                triples.append((s, p, o))
    return triples


def _format_relations(triples: list[tuple[str, str, str]]) -> list[dict]:
    counts = Counter(triples)
    return [
        {"subject": s, "predicate": p, "object": o, "mention_count": counts[(s, p, o)]}
        for s, p, o in sorted(counts)
    ]


def _scan_vms(trans_dir: Path) -> list[str]:
    if not trans_dir.exists():
        return []
    return sorted(
        d.name for d in trans_dir.iterdir()
        if d.is_dir() and d.name.upper().startswith("VM")
        and any(not p.name.startswith("._") for p in d.glob("*.transcription.json"))
    )


def _run_batch(args: argparse.Namespace, parser: argparse.ArgumentParser, cfg: dict) -> int:
    processed = Path(cfg.get("paths", {}).get("processed_dir", "data/processed"))
    trans_dir = processed / "transcriptions"
    out_dir = args.output_dir or (processed / "knowledge_graph_kggen")

    all_vms = _scan_vms(trans_dir)
    if not all_vms:
        parser.error(f"No transcription folders found under {trans_dir}")

    wanted_order = [_norm_vm(v) for v in (args.vm or [])]
    vm_by_upper = {v.upper(): v for v in all_vms}
    missing = [v for v in wanted_order if v not in vm_by_upper]
    if missing:
        parser.error(f"Requested VM(s) not found: {', '.join(missing)}")
    vms = [vm_by_upper[v] for v in dict.fromkeys(wanted_order)] if wanted_order else all_vms

    kggen = None
    plan = []
    written = skipped = failed = 0

    for vm in vms:
        interviews = _group_speaker_transcriptions(trans_dir / vm)
        for audio_name, speakers in interviews.items():
            if args.interview and audio_name != args.interview:
                continue

            dest = out_dir / vm / f"{audio_name}.kggen.json"
            if dest.exists() and not args.overwrite and not args.plan:
                if _is_complete_output(dest):
                    print(f"{vm}/{audio_name}: already exists in {out_dir.name}, skipping", file=sys.stderr)
                    skipped += 1
                    continue
                print(f"{vm}/{audio_name}: incomplete output in {out_dir.name}, re-extracting", file=sys.stderr)

            try:
                timeline, participant, interviewer = _timeline(speakers)
            except ValueError as exc:
                print(f"{vm}/{audio_name}: skipped ({exc})", file=sys.stderr)
                failed += 1
                continue

            blocks = list(_participant_blocks(timeline, participant, interviewer, block_segments=args.block_segments))
            n_part_segs = sum(1 for seg in timeline if seg.speaker == participant)
            info = {
                "filename": audio_name,
                "interview_type": _interview_type(audio_name),
                "participant": participant,
                "interviewer": interviewer,
                "n_participant_segments": n_part_segs,
                "blocks": len(blocks),
            }
            if args.plan:
                plan.append({"vm": vm, **info})
                continue

            if kggen is None:
                kggen = _create_kggen(parser, args.model, args.base_url, args.max_tokens, args.reasoning)

            t0 = time.perf_counter()
            all_triples: list[tuple[str, str, str]] = []
            block_details = []
            failed_blocks = 0

            for idx, (question, previous, current) in enumerate(blocks, 1):
                print(f"{vm}/{audio_name} [{args.model}] — block {idx}/{len(blocks)}", file=sys.stderr, flush=True)
                extracted: list[tuple[str, str, str]] = []
                ok = False
                for attempt in range(2):
                    try:
                        extracted = _extract_block_triples(
                            kggen, _block_input_text(question, previous, current), cluster=args.cluster
                        )
                        ok = True
                        break
                    except Exception as exc:
                        if attempt == 0:
                            print(
                                f"  block {idx} retry after {type(exc).__name__}",
                                file=sys.stderr, flush=True,
                            )
                        else:
                            print(
                                f"  block {idx} failed ({type(exc).__name__}), skipping block",
                                file=sys.stderr, flush=True,
                            )
                if not ok:
                    failed_blocks += 1

                all_triples.extend(extracted)
                block_details.append({
                    "block": idx,
                    "start_s": current[0].start,
                    "end_s": max(s.end for s in current),
                    "segments": list(dict.fromkeys(s.id for s in current)),
                    "relations_kggen": _format_relations(extracted),
                })

            elapsed = round(time.perf_counter() - t0, 2)
            if blocks and failed_blocks == len(blocks):
                print(
                    f"{vm}/{audio_name}: all {len(blocks)} blocks failed; refusing to save empty graph",
                    file=sys.stderr, flush=True,
                )
                failed += 1
                continue
            relations = _format_relations(all_triples)
            result = {
                **info,
                "model": args.model,
                "reasoning_effort": args.reasoning,
                "max_tokens": args.max_tokens,
                "cluster": args.cluster,
                "extractor": "KGGen",
                "extractor_version": version("kg-gen"),
                "failed_blocks": failed_blocks,
                "raw_relations_count": len(all_triples),
                "elapsed_seconds": elapsed,
                "relations": relations,
                "blocs": block_details,
            }
            _save_json(result, dest)
            written += 1
            print(
                f"Saved {vm}/{audio_name}.kggen.json: {len(relations)} unique relations "
                f"({len(all_triples)} raw), {failed_blocks}/{len(blocks)} failed blocks ({elapsed}s)",
                file=sys.stderr, flush=True,
            )

    if args.plan:
        print(json.dumps({"interviews": plan, "errors": failed}, indent=2))
        return int(not plan or failed > 0)

    print(
        f"KGGen batch complete ({out_dir.name}): {written} written, {skipped} skipped, {failed} failed",
        file=sys.stderr, flush=True,
    )
    return int(written == 0 and skipped == 0)


def main() -> int:
    cfg = _load_local_config()
    llm_cfg = cfg.get("llm", {})

    parser = argparse.ArgumentParser(description="Run local KGGen extraction via Ollama.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--batch", action="store_true", help="Process diarized transcripts under data/processed/transcriptions/")
    mode.add_argument("--dialogue", type=Path, help="Local JSON with 'question' and 'response' fields (default: synthetic example)")

    parser.add_argument("--vm", nargs="+", help="Restrict --batch to specific VM(s), e.g. --vm VM05 VM18")
    parser.add_argument("--interview", metavar="RECORDING.wav", help="Restrict --batch to one recording")
    parser.add_argument("--model", default=llm_cfg.get("model", DEFAULT_MODEL), help="Local Ollama model name")
    parser.add_argument("--base-url", default=llm_cfg.get("base_url", DEFAULT_BASE_URL), help="Local Ollama server URL")
    parser.add_argument("--max-tokens", type=int, default=int(llm_cfg.get("max_tokens", DEFAULT_MAX_TOKENS)))
    parser.add_argument(
        "--reasoning", choices=["default", "none", "low", "medium", "high"],
        default=llm_cfg.get("reasoning_effort", "low"),
        help="Reasoning effort for thinking models",
    )
    parser.add_argument("--block-segments", type=int, default=int(llm_cfg.get("block_segments", DEFAULT_BLOCK_SEGMENTS)))
    parser.add_argument("--cluster", action="store_true", help="Enable KGGen's LLM clustering pass per block")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory for .kggen.json files")
    parser.add_argument("--overwrite", action="store_true", help="Re-generate existing .kggen.json files")
    parser.add_argument("--plan", action="store_true", help="List matched interviews and block counts without calling Ollama")
    args = parser.parse_args()

    if args.batch:
        return _run_batch(args, parser, cfg)

    dialogue = json.loads(args.dialogue.read_text(encoding="utf-8-sig")) if args.dialogue else SYNTHETIC_EXAMPLE
    question = str(dialogue.get("question", "")).strip()
    response = str(dialogue.get("response") or dialogue.get("reponse") or "").strip()
    if not response:
        parser.error("Dialogue JSON must include a nonempty 'response' field.")

    kggen = _create_kggen(parser, args.model, args.base_url, args.max_tokens, args.reasoning)
    t0 = time.perf_counter()
    triples = _extract_block_triples(kggen, _build_input_text(question, response), cluster=args.cluster)
    elapsed = round(time.perf_counter() - t0, 2)
    out = {
        "filename": args.dialogue.name if args.dialogue else "synthetic_example",
        "model": args.model,
        "reasoning_effort": args.reasoning,
        "cluster": args.cluster,
        "extractor": "KGGen",
        "extractor_version": version("kg-gen"),
        "elapsed_seconds": elapsed,
        "relations": _format_relations(triples),
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())