"""Frozen construct / stimulus lexicons (pre-specified before looking at any Study 4 data).

Design rules (from the neuroscience + reviewer audit of `src/analysis/lnco_insights.py`):
- No condition words inside experience constructs (sync/async/mismatch only live in the
  manipulation-check constructs), no generic valence words (good/nice/okay/like) in calm.
- Stimulus descriptions are not experiences: "see/watch my body from behind" is the designed
  3PP stimulus, so seeing-type predicates never count as disembodiment or self-location.
- Multi-label: a relation may match several constructs; no first-match-wins ordering, no
  fallback from the LLM `category` label (avoids circularity).
- Lexical traps handled explicitly: light (luminance), outside (outdoors), like (comparison),
  detach (cognitive decentering), drift (mind drifting), rise/risk.

Every regex is applied to lower-cased "predicate object" text unless stated otherwise.
Change this file only with a new LEXICON_VERSION, and report results per version.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

SEEING = re.compile(r"^(see|saw|seen|watch\w*|look\w*|observ\w*|view\w*|notice\w*|perceiv\w*)\b")


@dataclass(frozen=True)
class Construct:
    key: str
    label: str
    pattern: re.Pattern
    exclude: re.Pattern | None = None
    block_seeing: bool = False      # drop matches whose predicate is a seeing verb
    family: str = "exploratory"     # "confirmatory" | "exploratory" | "manipulation_check"
    expected: str = ""              # pre-specified direction, documentation only

    def matches(self, predicate: str, obj: str) -> bool:
        p, o = predicate.lower().strip(), obj.lower().strip()
        text = f"{p} {o}"
        if not self.pattern.search(text):
            return False
        if self.exclude is not None and self.exclude.search(text):
            return False
        if self.block_seeing and SEEING.search(p):
            return False
        return True


def _rx(s: str) -> re.Pattern:
    return re.compile(s, re.I)


CONSTRUCTS: list[Construct] = [
    # --- Manipulation check (did participants notice the visuo-vestibular (a)synchrony?) ---
    Construct(
        "mismatch_detected", "Noticed visuo-physical mismatch",
        _rx(r"\b(mismatch\w*|desync\w*|asynchron\w*|out of sync|out of phase|delay\w*|lag\w*|offset|"
            r"not (?:in )?sync\w*|discrepan\w*|inconsisten\w*|incongru\w*)\b"),
        family="manipulation_check", expected="Async > Sync"),
    Construct(
        "synchrony_perceived", "Perceived visuo-physical synchrony",
        _rx(r"\b(in sync\w*|synchron\w*|coincid\w*|correspond\w*|congruen\w*|aligned|"
            r"match\w*)\b"),
        exclude=_rx(r"\b(mismatch\w*|desync\w*|asynchron\w*|out of sync)\b"),
        family="manipulation_check", expected="Sync > Async"),
    # --- Confirmatory family (Holm) ---
    Construct(
        "floating", "Floating / lightness",
        _rx(r"\b(float\w*|weightless\w*|levitat\w*|lighter|lightness|light(?:\s+body|\s+weight)?$|"
            r"hover\w*|flying|fly|buoyan\w*|drift\w* (?:away|up|off)|lifted|lift\w* up)\b"),
        exclude=_rx(r"\b(sun\s*light|bright\w*|colou?r\w*|lamp|ray\w*|reflection|light(?:s)? (?:on|in|of) )|"
                    r"\b(mind|thought\w*)\b"),
        block_seeing=True, family="confirmatory", expected="Sync > Async (integration) or Async >= Sync (vection)"),
    Construct(
        "disembodiment", "Disembodiment / out-of-body",
        _rx(r"(out of (?:my |the )?body|outside (?:of )?(?:my |the |own )?body|disembod\w*|"
            r"(?:leave|left|leaving) (?:my |the )?body|(?:detach\w*|separat\w*|disconnect\w*|dissociat\w*) "
            r"(?:from )?(?:my |the |own )?(?:physical )?body|body (?:dissolv\w*|disappear\w*|vanish\w*)|"
            r"(?:lose|lost|losing) (?:the )?(?:sense|feeling) of (?:my |the )?body|"
            r"(?:not|no longer) (?:in|inside) (?:my |the )?body|\bobe\b|out-of-body)"),
        block_seeing=True, family="confirmatory", expected="Sync > Async (integration model)"),
    Construct(
        "calm", "Calm / relaxation",
        _rx(r"\b(calm\w*|relax\w*|peace\w*|at ease|serene|serenity|tranquil\w*|sooth\w*|restful|"
            r"unwind\w*|quiet mind|zen)\b"),
        family="confirmatory", expected="Sync > Async"),
    Construct(
        "anxiety_discomfort", "Anxiety / discomfort",
        _rx(r"\b(anxi\w*|nervous\w*|fear\w*|afraid|scar(?:ed|y|e)|panic\w*|stress\w*|tense|tension|"
            r"uncomfortable|discomfort|unpleasant|uneas\w*|worr\w*|irritat\w*|annoy\w*|frustrat\w*)\b"),
        family="confirmatory", expected="Async > Sync"),
    # --- Exploratory constructs ---
    Construct(
        "self_location_shift", "Self-location shift",
        _rx(r"^(be|was|were|feel|felt|locate\w*|float\w*|sit|sat|stand|move\w*|go|went|transport\w*)\b.*"
            r"\b(above|over (?:the )?(?:lake|water|body)|behind (?:my|the) (?:own )?body|in(?:side)? (?:the )?avatar|"
            r"in(?:side)? (?:the )?virtual body|in (?:the )?(?:lake|water|scene|virtual (?:world|environment))|"
            r"elsewhere|somewhere else|two places|in front of (?:my|the) body)\b"),
        block_seeing=True, expected="Sync > Async (integration model)"),
    Construct(
        "avatar_identification", "Avatar identification",
        _rx(r"(\b(avatar|virtual body|virtual self|figure|body in front|other body)\b.*\b(me|myself|mine|my own|"
            r"my body|identif\w*|own\w*)\b|\bidentif\w* (?:with )?(?:the )?(?:avatar|virtual body|figure)|"
            r"\b(?:own|owned|ownership)\b.*\b(avatar|virtual body)\b)"),
        block_seeing=True, expected="Sync > Async"),
    Construct(
        "avatar_as_other", "Avatar as other / object",
        _rx(r"\b(avatar|virtual body|figure|body in front|other body)\b.*\b(someone else|other person|stranger|"
            r"puppet|doll|robot|another person|not me|object|mannequin)\b"),
        expected="Async > Sync"),
    Construct(
        "presence_immersion", "Presence / immersion",
        _rx(r"\b(immers\w*|presence|really there|being there|feel (?:like )?(?:i was )?there|"
            r"part of (?:the )?(?:scene|environment|nature|world)|realistic|real place)\b"),
        expected="Sync > Async"),
    Construct(
        "unreality", "Unreality / dream-like state",
        _rx(r"\b(unreal\w*|surreal\w*|dream\w*|trance|hallucinat\w*|psychedelic|altered state|weird state)\b"),
        expected="open"),
    Construct(
        "motion_felt", "Felt body / platform motion",
        _rx(r"\b(mov\w*|motion|rock\w*|oscillat\w*|swing\w*|sway\w*|up and down|bounc\w*|wave\w* motion|"
            r"tilt\w*|vibrat\w*|cradl\w*)\b"),
        exclude=_rx(r"\b(emotion\w*|moving (?:experience|moment))\b"),
        expected="ceiling (designed stimulus)"),
    Construct(
        "dizziness_nausea", "Dizziness / nausea",
        _rx(r"\b(dizz\w*|nause\w*|sick\w*|vertig\w*|disorient\w*|spinning|queas\w*|motion sickness)\b"),
        expected="Async > Sync"),
    Construct(
        "heaviness", "Heaviness",
        _rx(r"\b(heav(?:y|ier|iness)|sink\w*|weighed down|grounded|pulled down)\b"),
        expected="open (relaxation sign vs anchoring)"),
    Construct(
        "tingling_numbness", "Tingling / numbness / warmth",
        _rx(r"\b(tingl\w*|numb\w*|warm\w*|warmth|pins and needles|prickl\w*|heat)\b"),
        exclude=_rx(r"\bwarm[- ]?up\b"),
        expected="open"),
    Construct(
        "focus_absorption", "Focus / absorption",
        _rx(r"\b(focus\w*|concentrat\w*|attention|attentive|absorb\w*|mindful\w*|present moment|"
            r"clear (?:mind|head))\b"),
        expected="Sync > Async"),
    Construct(
        "mind_wandering", "Mind-wandering / distraction",
        _rx(r"\b(distract\w*|wander\w*|mind drift\w*|thought\w* (?:came|drift\w*|wander\w*)|"
            r"think\w* about (?:other|something else|work|daily)|bored\w*|boring)\b"),
        expected="Async > Sync"),
    Construct(
        "drowsiness", "Drowsiness / sleepiness",
        _rx(r"\b(sleep\w*|drows\w*|tired\w*|doz\w*|fall asleep|fell asleep|asleep)\b"),
        expected="open"),
    Construct(
        "time_distortion", "Time distortion",
        _rx(r"\b(time (?:fl[eo]w|pass\w*|went|stop\w*|slow\w*|fast)|lost track of time|track of time|"
            r"timeless\w*|sense of time|longer than|shorter than)\b"),
        expected="open"),
]

CONSTRUCT_BY_KEY = {c.key: c for c in CONSTRUCTS}
CONFIRMATORY = [c.key for c in CONSTRUCTS if c.family == "confirmatory"]
MANIPULATION = [c.key for c in CONSTRUCTS if c.family == "manipulation_check"]


# --- Stimulus taxonomy for subjects of non-participant edges (ordered: specific first) -------
STIMULI: list[tuple[str, str, re.Pattern]] = [
    ("mismatch", "Visuo-physical mismatch",
     _rx(r"\b(mismatch\w*|desync\w*|asynchron\w*|out of sync|delay\w*|lag\w*|offset|discrepan\w*)\b")),
    ("visual_motion", "Visual (virtual) motion",
     _rx(r"\b(visual|virtual|camera|image|view|screen|scene|video|avatar)\w* (?:mov\w*|motion|rock\w*|wave\w*|oscillat\w*)\b")),
    ("platform", "Physical platform motion",
     _rx(r"\b(platform|bed|chair|seat|table|motor|machine|device|physical (?:mov\w*|motion)|vibration\w*|"
         r"mattress)\b")),
    ("motion_generic", "Motion (unspecified source)",
     _rx(r"\b(mov\w*|motion|rocking|oscillat\w*|swing\w*|sway\w*|up and down)\b")),
    ("avatar_3pp", "Avatar / 3PP view of body",
     _rx(r"\b(avatar|virtual body|virtual self|body in front|other body|figure|third person|3pp|perspective|"
         r"own body in vr|silhouette)\b")),
    ("voice", "Narrator voice / instructions",
     _rx(r"\b(voice|narrator|instruction\w*|guide|guidance|audio|speaker|recording|guided meditation)\b")),
    ("sound", "Ambient sound / music",
     _rx(r"\b(sound\w*|music|noise\w*|bird\w*|wave sound\w*|ambient)\b")),
    ("breathing", "Breathing / meditation exercise",
     _rx(r"\b(breath\w*|meditat\w*|exercise|counting|practice)\b")),
    ("visual_scene", "Visual VR scene (lake, nature)",
     _rx(r"\b(lake|water|lotus\w*|flower\w*|rock\w*|stone\w*|nature|scene\w*|scenery|environment|landscape|"
         r"sky|sun|sunlight|tree\w*|mountain\w*|horizon|vr|virtual (?:world|reality|environment)|headset|"
         r"visual\w*|image\w*|color\w*|colour\w*)\b")),
]

CAUSAL_PREDICATES = re.compile(
    r"^(cause\w*|make|made|induc\w*|help\w*|give|gave|trigger\w*|creat\w*|lead|led|bring|brought|produc\w*|"
    r"increas\w*|reduc\w*|decreas\w*|prevent\w*|stop\w*|distract\w*|disturb\w*|enhanc\w*|intensif\w*|"
    r"break|broke|calm\w*|relax\w*|interrupt\w*|affect\w*|influenc\w*|contribut\w*|allow\w*|enabl\w*|"
    r"keep|kept|evok\w*|generat\w*|amplif\w*|block\w*|hinder\w*|disrupt\w*|support\w*|facilitat\w*)\b", re.I)


def classify_stimulus(subject: str) -> str | None:
    s = subject.lower().strip()
    if s in ("participant", "interviewer", "experimenter", "i", "me"):
        return None
    for key, _, pat in STIMULI:
        if pat.search(s):
            return key
    return None


STIMULUS_LABELS = {k: lbl for k, lbl, _ in STIMULI}


def constructs_in(predicate: str, obj: str) -> list[str]:
    return [c.key for c in CONSTRUCTS if c.matches(predicate, obj)]


def constructs_in_free_text(text: str) -> list[str]:
    """Used on interviewer turns (probing control): polarity-free, no seeing-verb block."""
    t = text.lower()
    out = []
    for c in CONSTRUCTS:
        if c.pattern.search(t) and not (c.exclude is not None and c.exclude.search(t)):
            out.append(c.key)
    return out


QUALIFIER_PHASES = [
    ("early", _rx(r"\b(start\w*|begin\w*|first|initial\w*|early|at (?:the )?outset)\b")),
    ("late", _rx(r"\b(end\w*|last|later|final\w*|after a while|towards? the end|eventually)\b")),
    ("middle", _rx(r"\b(middle|during|while|halfway|mid)\b")),
]


def qualifier_phase(q: str | None) -> str | None:
    if not q:
        return None
    for key, pat in QUALIFIER_PHASES:
        if pat.search(q):
            return key
    return None
