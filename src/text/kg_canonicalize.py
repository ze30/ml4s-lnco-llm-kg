"""Corpus-level entity/predicate canonicalization and edge deduplication for LLM KGs.

Transforms raw block-extracted `.llm-kg.json` files into canonicalized, deduplicated
knowledge graphs while preserving full verbatim evidence provenance and compatibility
with `viewer/index.html`.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from typing import Any

import numpy as np

from src.config import config, logger
from src.text.llm_knowledge_graph import _save_graph

_LEADING_NOISE = re.compile(
    r"^(?:the|a|an|my|their|his|her|this|that|these|those|"
    r"some|very|really|quite|pretty|slightly|a bit of|a bit|kind of|sort of|like)\s+",
    re.IGNORECASE,
)
_NEG_PRED_RE = re.compile(
    r"^(?:did\s+not|didn't|do\s+not|don't|does\s+not|doesn't|"
    r"could\s+not|couldn't|can\s+not|cannot|can't|"
    r"was\s+not|wasn't|were\s+not|weren't|would\s+not|wouldn't|never|not)\s+",
    re.IGNORECASE,
)
_NEG_OBJ_PREFIX_RE = re.compile(r"^(?:not|no)\s+", re.IGNORECASE)
_NOTHING_PREFIX_RE = re.compile(r"^nothing(?:\s+(.+))?$", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")
_PUNCT_EDGE = " .,;:!?'\"`()[]{}"


def normalize_negation(predicate: str, obj: str, polarity: str) -> tuple[str, str, str]:
    """Strip negation words leaked into predicate/object and fold them into `polarity`.

    Prevents both double-negation ("experience nothing different" + negated) and
    unflagged negation ("think not physical" + affirmed).
    """
    p = predicate.strip()
    o = obj.strip()
    pol = polarity
    found_neg = False

    m_pred = _NEG_PRED_RE.match(p)
    if m_pred:
        rest = p[m_pred.end():].strip()
        if rest:
            p = rest
            found_neg = True

    m_nothing = _NOTHING_PREFIX_RE.match(o)
    if m_nothing:
        tail = (m_nothing.group(1) or "").strip()
        o = f"something {tail}" if tail else "anything"
        found_neg = True
    else:
        m_obj = _NEG_OBJ_PREFIX_RE.match(o)
        if m_obj:
            rest = o[m_obj.end():].strip()
            if rest:
                o = rest
                found_neg = True

    if found_neg:
        pol = "negated"
    return p, o, pol

PARTICIPANT_ALIASES = {"participant", "the participant", "interviewee", "subject", "i", "me", "myself", "self"}

# Paired body parts and fixed plurals that should not be singularized ("close eyes" -> "close eye").
_KEEP_PLURAL = {
    "eyes", "legs", "arms", "hands", "feet", "ears", "shoulders", "knees",
    "headphones", "glasses", "surroundings", "clothes",
}
_JUNK_QUALIFIERS = {
    "though", "really", "just", "too", "also", "at all", "actually",
    "honestly", "anyway", "still", "kind of", "sort of",
}

# Common interview past-tense verbs that WordNet leaves unlemmatized due to homograph lemmas
# (e.g. "felt" as in "to felt wool", "saw" as in "to saw wood", "found" as in "to found a city").
_VERB_OVERRIDES = {
    "felt": "feel",
    "saw": "see",
    "seen": "see",
    "thought": "think",
    "heard": "hear",
    "found": "find",
    "kept": "keep",
    "lost": "lose",
    "made": "make",
    "got": "get",
    "went": "go",
    "came": "come",
    "became": "become",
    "began": "begin",
    "took": "take",
    "gave": "give",
    "knew": "know",
    "sat": "sit",
    "stood": "stand",
    "broke": "break",
    "broken": "break",
}


def _get_lemmatizer():
    import nltk
    from nltk.stem import WordNetLemmatizer
    for res in ("corpora/wordnet", "corpora/wordnet.zip"):
        try:
            nltk.data.find(res)
            break
        except LookupError:
            continue
    else:
        nltk.download("wordnet", quiet=True)
    return WordNetLemmatizer()


def normalize_entity(text: str, lemmatizer=None) -> str:
    """Clean surface form of an entity while preserving canonical meaning."""
    s = _WS_RE.sub(" ", text.strip()).strip(_PUNCT_EDGE).lower()
    if s in PARTICIPANT_ALIASES:
        return "participant"
    prev = None
    while prev != s:
        prev = s
        s = _LEADING_NOISE.sub("", s).strip(_PUNCT_EDGE)
    if not s:
        return text.strip().lower()
    if lemmatizer is not None:
        words = s.split()
        # Singularize head noun (last token) only when safe
        if len(words[-1]) > 3 and not words[-1].endswith("ss") and words[-1] not in _KEEP_PLURAL:
            words[-1] = lemmatizer.lemmatize(words[-1], pos="n")
        s = " ".join(words)
    return s


def normalize_predicate(text: str, lemmatizer=None) -> str:
    """Normalize a verb phrase predicate into a compact canonical form."""
    s = _WS_RE.sub(" ", text.strip()).strip(_PUNCT_EDGE).lower()
    if not s:
        return text.strip().lower()
    if lemmatizer is not None:
        words = s.split()
        words[0] = _VERB_OVERRIDES.get(words[0], lemmatizer.lemmatize(words[0], pos="v"))
        s = " ".join(words)
    return s


# Opposite-pole token pairs that dense embeddings can map close together.
_ANTONYM_TOKEN_PAIRS = {
    frozenset(pair) for pair in (
        ("light", "heavy"), ("lighter", "heavier"), ("connected", "disconnected"),
        ("connection", "disconnection"), ("inside", "outside"), ("comfortable", "uncomfortable"),
        ("relaxed", "tense"), ("relaxed", "anxious"), ("relaxed", "stressed"),
        ("calm", "scared"), ("calm", "anxious"), ("warm", "cold"), ("warmer", "colder"),
        ("floating", "sinking"), ("floating", "grounded"), ("fast", "slow"),
        ("faster", "slower"), ("high", "low"), ("higher", "lower"), ("better", "worse"),
        ("good", "bad"), ("pleasant", "unpleasant"), ("familiar", "unfamiliar"),
        ("familiar", "weird"), ("easy", "difficult"), ("easy", "hard"),
        ("sync", "async"), ("synchronous", "asynchronous"), ("present", "absent"),
        ("awake", "asleep"), ("normal", "weird"), ("real", "unreal"), ("same", "different"),
        ("first", "second"), ("first", "third"), ("close", "open"), ("up", "down"),
        ("safe", "unsafe"), ("stable", "unstable"), ("physical", "non-physical"),
        ("natural", "unnatural"),
    )
}
_ANTONYM_PHRASE_PAIRS = {
    frozenset(("in sync", "out of sync")),
    frozenset(("first person", "third person")),
}
_MORPH_NEG_PREFIXES = ("un", "dis", "non-", "non ", "im", "ir", "in")


def _is_morph_neg_pair(a: str, b: str) -> bool:
    short, long_ = (a, b) if len(a) < len(b) else (b, a)
    if len(short) < 4:
        return False
    for pref in _MORPH_NEG_PREFIXES:
        if not long_.startswith(pref):
            continue
        # Reject the preposition "in " (e.g. "in bed" vs "bed"); keep bound prefix "in-" ("insignificant").
        if pref == "in" and long_[2:3].isspace():
            continue
        if long_[len(pref):].strip() == short:
            return True
    return False


def terms_are_antonyms(a: str, b: str) -> bool:
    """True when two normalized entity phrases are opposite poles or morphological negations."""
    if a == b:
        return False
    if frozenset((a, b)) in _ANTONYM_PHRASE_PAIRS or _is_morph_neg_pair(a, b):
        return True
    ta, tb = a.split(), b.split()
    if len(ta) == len(tb):
        diffs = [(wa, wb) for wa, wb in zip(ta, tb) if wa != wb]
        if len(diffs) == 1:
            wa, wb = diffs[0]
            if frozenset((wa, wb)) in _ANTONYM_TOKEN_PAIRS or _is_morph_neg_pair(wa, wb):
                return True
    return False


def encode_terms(terms: list[str], embed_model: str = "all-MiniLM-L6-v2") -> np.ndarray:
    """Encode unique strings with SentenceTransformer (prefers local cache offline)."""
    from sentence_transformers import SentenceTransformer

    device = config.get("processing.device", "cpu")
    if device not in ("cuda", "mps"):
        device = "cpu"
    try:
        model = SentenceTransformer(embed_model, device=device, local_files_only=True)
    except Exception:
        model = SentenceTransformer(embed_model, device=device)
    return model.encode(terms, normalize_embeddings=True, show_progress_bar=False)


def greedy_cluster(
    uniques: list[str],
    embs: np.ndarray | None,
    threshold: float,
    protected: set[str] | None = None,
    antonym_guard: bool = True,
) -> dict[str, str]:
    """Frequency-ordered greedy merge with optional cluster-wide antonym protection."""
    protected = protected or set()
    if not uniques or embs is None or len(uniques) == 1:
        return {t: t for t in uniques}

    reps: list[int] = []
    members: dict[str, list[str]] = defaultdict(list)
    mapping: dict[str, str] = {}
    for i, term in enumerate(uniques):
        if term in protected:
            mapping[term] = term
            members[term].append(term)
            continue
        if reps:
            sims = embs[reps] @ embs[i]
            order = np.argsort(sims)[::-1] if antonym_guard else [int(np.argmax(sims))]
            matched = False
            for pos in order:
                if float(sims[pos]) < threshold:
                    break
                cand = uniques[reps[int(pos)]]
                if antonym_guard and any(terms_are_antonyms(term, m) for m in members[cand]):
                    continue
                mapping[term] = cand
                members[cand].append(term)
                matched = True
                break
            if matched:
                continue
        reps.append(i)
        mapping[term] = term
        members[term].append(term)
    return mapping


def _cluster_terms(
    terms: list[str],
    threshold: float,
    use_embeddings: bool = True,
    embed_model: str = "all-MiniLM-L6-v2",
    protected: set[str] | None = None,
    antonym_guard: bool = True,
) -> dict[str, str]:
    """Greedy frequency-ordered embedding merge returning {term -> canonical_term}."""
    uniques = [t for t, _ in Counter(terms).most_common()]
    if not uniques or not use_embeddings or len(uniques) == 1:
        return {t: t for t in uniques}

    try:
        embs = encode_terms(uniques, embed_model=embed_model)
    except Exception as exc:
        logger.warning(f"Embedding canonicalization unavailable ({exc}); using surface normalization only.")
        return {t: t for t in uniques}

    return greedy_cluster(uniques, embs, threshold, protected=protected, antonym_guard=antonym_guard)


def _merge_relations(
    relations: list[dict[str, Any]],
    entity_map: dict[str, str],
    pred_map: dict[str, str],
    lemmatizer,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    raw_entities = set()
    raw_preds = set()
    grouped: dict[tuple, list[dict[str, Any]]] = defaultdict(list)

    for rel in relations:
        raw_s = rel["subject"].strip()
        raw_p = rel["predicate"].strip()
        raw_o = rel["object"].strip()
        raw_entities.add(raw_s.lower())
        raw_entities.add(raw_o.lower())
        raw_preds.add(raw_p.lower())

        clean_p, clean_o, pol = normalize_negation(raw_p, raw_o, rel.get("polarity", "affirmed"))
        norm_s = normalize_entity(raw_s, lemmatizer)
        norm_p = normalize_predicate(clean_p, lemmatizer)
        norm_o = normalize_entity(clean_o, lemmatizer)
        can_s = entity_map.get(norm_s, norm_s)
        can_p = pred_map.get(norm_p, norm_p)
        can_o = entity_map.get(norm_o, norm_o)

        mod = rel.get("modality", "stated")
        grouped[(can_s, can_p, can_o, pol, mod)].append(rel)

    merged: list[dict[str, Any]] = []
    canon_entities = set()
    canon_preds = set()

    for (s, p, o, pol, mod), items in grouped.items():
        canon_entities.add(s)
        canon_entities.add(o)
        canon_preds.add(p)

        # Deduplicate evidence quotes while preserving chronological order.
        seen_ev = set()
        evidence = []
        for item in items:
            for ev in item.get("evidence", []):
                key = (ev.get("segment_id"), ev.get("quote"))
                if key not in seen_ev:
                    seen_ev.add(key)
                    evidence.append(ev)
        evidence.sort(key=lambda e: (e.get("start", 0.0), e.get("end", 0.0)))

        qualifiers = list(dict.fromkeys(
            q for item in items
            if isinstance(item.get("qualifier"), str)
            and (q := item["qualifier"].strip())
            and q.lower() not in _JUNK_QUALIFIERS
        ))
        cats = [item["category"] for item in items if item.get("category")]
        category = Counter(cats).most_common(1)[0][0] if cats else None

        entry: dict[str, Any] = {
            "subject": s,
            "predicate": p,
            "object": o,
            "polarity": pol,
            "modality": mod,
            "qualifier": "; ".join(qualifiers) if qualifiers else None,
            "evidence": evidence,
            "mention_count": len(items),
        }
        if qualifiers:
            entry["qualifiers"] = qualifiers
        if category is not None:
            entry["category"] = category
        merged.append(entry)

    # Sort deterministically by earliest evidence timestamp then mention frequency.
    merged.sort(key=lambda r: (
        r["evidence"][0].get("start", 0.0) if r["evidence"] else 0.0,
        -r["mention_count"],
        r["subject"],
        r["predicate"],
        r["object"],
    ))

    n_raw = len(relations)
    n_can = len(merged)
    n_star_raw = sum(1 for r in relations if normalize_entity(r["subject"]) == "participant")
    n_star_can = sum(1 for r in merged if r["subject"] == "participant")
    stats = {
        "raw_relations": n_raw,
        "canonical_relations": n_can,
        "duplicate_rate": round(1.0 - (n_can / n_raw), 4) if n_raw else 0.0,
        "unique_entities_raw": len(raw_entities),
        "unique_entities_canonical": len(canon_entities),
        "entity_compression": round(1.0 - (len(canon_entities) / len(raw_entities)), 4) if raw_entities else 0.0,
        "unique_predicates_raw": len(raw_preds),
        "unique_predicates_canonical": len(canon_preds),
        "star_ratio_raw": round(n_star_raw / n_raw, 4) if n_raw else 0.0,
        "star_ratio_canonical": round(n_star_can / n_can, 4) if n_can else 0.0,
    }
    return merged, stats


def canonicalize_directory(
    input_dir: Path,
    output_dir: Path,
    entity_threshold: float = 0.78,
    predicate_threshold: float = 0.80,
    use_embeddings: bool = True,
    antonym_guard: bool = True,
) -> dict[str, Any]:
    """Canonicalize all `.llm-kg.json` files under `input_dir` jointly across the corpus."""
    files = sorted(input_dir.glob("*/*.llm-kg.json"))
    if not files:
        raise FileNotFoundError(f"No .llm-kg.json files found under {input_dir}")

    lemmatizer = _get_lemmatizer()
    loaded: list[tuple[Path, dict[str, Any]]] = []
    all_entities: list[str] = []
    all_preds: list[str] = []

    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        loaded.append((path, data))
        for rel in data.get("relations", []):
            clean_p, clean_o, _ = normalize_negation(
                rel["predicate"], rel["object"], rel.get("polarity", "affirmed")
            )
            s = normalize_entity(rel["subject"], lemmatizer)
            o = normalize_entity(clean_o, lemmatizer)
            p = normalize_predicate(clean_p, lemmatizer)
            if s != "participant":
                all_entities.append(s)
            if o != "participant":
                all_entities.append(o)
            all_preds.append(p)

    entity_map = _cluster_terms(
        all_entities,
        threshold=entity_threshold,
        use_embeddings=use_embeddings,
        protected={"participant"},
        antonym_guard=antonym_guard,
    )
    pred_map = _cluster_terms(
        all_preds,
        threshold=predicate_threshold,
        use_embeddings=use_embeddings,
        antonym_guard=False,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    corpus_raw = corpus_can = 0
    entity_participants: dict[str, set[str]] = defaultdict(set)

    for path, data in loaded:
        vm = path.parent.name
        merged, stats = _merge_relations(data.get("relations", []), entity_map, pred_map, lemmatizer)
        corpus_raw += stats["raw_relations"]
        corpus_can += stats["canonical_relations"]
        for rel in merged:
            for node in (rel["subject"], rel["object"]):
                if node != "participant":
                    entity_participants[node].add(vm)

        out_graph = {
            **data,
            "canonicalized": True,
            "canonicalization_config": {
                "entity_threshold": entity_threshold,
                "predicate_threshold": predicate_threshold,
                "use_embeddings": use_embeddings,
                "antonym_guard": antonym_guard,
            },
            "canonicalization_stats": stats,
            "relations": merged,
        }
        dest = output_dir / vm / path.name
        _save_graph(out_graph, dest)

    shared_entities = sum(1 for vms in entity_participants.values() if len(vms) >= 2)
    summary = {
        "n_interviews": len(loaded),
        "corpus_raw_relations": corpus_raw,
        "corpus_canonical_relations": corpus_can,
        "corpus_duplicate_rate": round(1.0 - (corpus_can / corpus_raw), 4) if corpus_raw else 0.0,
        "unique_entities_before": len(set(all_entities)),
        "unique_entities_after": len(set(entity_map.values())),
        "unique_predicates_before": len(set(all_preds)),
        "unique_predicates_after": len(set(pred_map.values())),
        "shared_entities_ge2_vms": shared_entities,
        "entity_map_size": len(entity_map),
        "predicate_map_size": len(pred_map),
    }
    _save_graph(
        {"summary": summary, "entity_map": entity_map, "predicate_map": pred_map},
        output_dir / "canonical_vocab.json",
    )
    logger.info(
        f"Canonicalized {len(loaded)} graphs into {output_dir}: "
        f"{corpus_raw} -> {corpus_can} relations "
        f"({summary['unique_entities_before']} -> {summary['unique_entities_after']} entities)"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Canonicalize and deduplicate LLM knowledge graphs.")
    parser.add_argument("--input-dir", type=Path, default=None, help="Directory with VMxx/*.llm-kg.json")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory for canonical graphs")
    parser.add_argument("--entity-threshold", type=float, default=0.78)
    parser.add_argument("--predicate-threshold", type=float, default=0.80)
    parser.add_argument("--no-embeddings", action="store_true", help="Disable embedding merge (ablation)")
    parser.add_argument("--no-antonym-guard", action="store_true", help="Disable opposite-pole merge protection")
    args = parser.parse_args()

    processed = Path(config.get("paths.processed_dir", "data/processed"))
    in_dir = args.input_dir or (processed / "knowledge_graph_llm")
    out_dir = args.output_dir or (processed / f"{in_dir.name}_canonical")

    summary = canonicalize_directory(
        in_dir,
        out_dir,
        entity_threshold=args.entity_threshold,
        predicate_threshold=args.predicate_threshold,
        use_embeddings=not args.no_embeddings,
        antonym_guard=not args.no_antonym_guard,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
