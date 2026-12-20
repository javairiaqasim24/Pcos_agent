from __future__ import annotations

import re
from typing import Any

from .labs import ANALYTES, find_labs
from .negation import not_a_patient_finding

ROUTINE_TESTS = ("TSH", "prolactin", "17-hydroxyprogesterone", "FSH")
# "high-normal" / "low-normal" are normal results, not abnormal ones.
NORMAL_RE = re.compile(r"\b(?:normal|within (?:the )?(?:laboratory )?reference ranges?|within range|not elevated|unremarkable)\b", re.I)
ABNORMAL_RE = re.compile(
    r"\b(?:abnormal|elevated|raised|increased|markedly elevated|above (?:the )?reference range|"
    r"high(?![- ]normal)|low(?![- ]normal)|undetectable|suppressed)\b",
    re.I,
)
UNAVAILABLE_RE = re.compile(r"\b(?:no|not available|unavailable|not (?:measured|tested|reported|done))\b", re.I)
# A segment is the stretch of a clause that belongs to one analyte; split at depth 0 only, so
# "(reference range, 0.4 to 4.8)" stays whole.
SEGMENT_BREAK_RE = re.compile(r",|;|\s+(?:and|with|while|whereas)\s+", re.I)
NEGATION_RE = re.compile(r"\b(?:no|not|without|denies|denied|absent|negative for)\b", re.I)
NEGATION_RESET_RE = re.compile(r"\b(?:but|however|although|while|whereas)\b|\band\s+(?:has|have|is|shows?|there)\b", re.I)

RED_FLAG_PATTERNS = (
    ("pregnancy", r"\bpositive pregnancy test\b|\b(?:patient|she) is pregnant\b|\bconfirmed pregnancy\b"),
    ("rapid_virilization", r"\b(?:rapidly progressive hirsutism|sudden virilization|rapid virilization|deepening voice)\b"),
    ("virilization", r"\bclitoromegaly\b|\bclitoral\s+(?:hypertrophy|enlargement)\b|\bclitoris\s+(?:is\s+|was\s+)?(?:hypertrophied|enlarged)\b|\bdeepening of (?:the|her) voice\b|\bvoice deepening\b|\btemporal (?:balding|recession)\b|\bvirili[sz]ation\b"),
    ("marked_androgen_elevation", r"\btestosterone\b[^.]{0,50}\b(?:more than|over|greater than)\s+(?:two|three|four|2|3|4)\s+times\b|\bmarkedly elevated (?:total |free )?testosterone\b"),
    ("ovarian_or_adrenal_mass", r"\b(?:ovarian|adrenal|adnexal|pelvic|abdominal)\s+(?:mass|tumou?r|neoplasm)\b|\bpalpable\s+(?:[\w-]+\s+){0,2}mass\b|\b(?:complex|solid)\s+(?:[\w-]+\s+){0,3}(?:lesion|mass)\s+arising\s+from\b"),
    ("exogenous_androgen", r"\b(?:using|taking|receiving)\s+exogenous\s+(?:testosterone|androgens?)\b|\bexogenous testosterone\b"),
    ("cushing_syndrome", r"\bCushing(?:'s)? syndrome\b"),
    ("galactorrhea", r"\bgalactorrh(?:o)?ea\b|\bnipple discharge\b"),
    ("cortisol_excess", r"\b(?:elevated|high|raised|non-?suppressed|unsuppressed)\s+(?:morning\s+|serum\s+|urinary\s+|urine\s+)?cortisol\b"),
)
CUSHING_FEATURES = (
    r"\bwide purple striae\b|\bviolaceous striae\b",
    r"\bproximal muscle weakness\b|\bproximal myopathy\b",
    r"\beasy bruising\b",
    r"\bplethoric face\b|\bface is plethoric\b|\bfacial plethora\b",
    r"\bmoon face\b|\bbuffalo hump\b|\bdorsocervical fat pad\b",
    r"\bhypertension\b",
)
HYPOTHALAMIC_FEATURES = (
    r"\b(?:endurance|elite|professional|competitive)\s+(?:athlete|runner|triathlete|cyclist|swimmer|dancer)\b|\b(?:triathlete|marathon runner|ballet dancer)\b|\bintensive exercise\b|\btrains?\s+(?:about\s+|around\s+)?\d+\s+hours\b",
    r"\blow energy availability\b|\benergy availability\s+(?:below|<|of less than)\b|\b(?:anorexia|bulimia)\s+nervosa\b|\beating disorder\b|\bcaloric restriction\b",
    r"\bBMI\s*(?:is|of|:)?\s*1[0-7](?:\.\d+)?\b",
    r"\blow FSH and LH\b|\blow (?:gonadotropins?|LH and FSH)\b|\bLH (?:is )?(?:low|undetectable)\b",
)
BP_RE = re.compile(r"\bblood pressure\s+(?:of\s+|is\s+|was\s+)?(?P<sys>\d{2,3})\s*/\s*(?P<dia>\d{2,3})", re.I)


def _sentences(text: str) -> list[tuple[int, int, str]]:
    spans = []
    start = 0
    for match in re.finditer(r"(?<=[.!?])\s+", text):
        end = match.start()
        if text[start:end].strip():
            left = start + len(text[start:end]) - len(text[start:end].lstrip())
            right = end - (len(text[start:end]) - len(text[start:end].rstrip()))
            spans.append((left, right, text[left:right]))
        start = match.end()
    if text[start:].strip():
        left = start + len(text[start:]) - len(text[start:].lstrip())
        spans.append((left, len(text.rstrip()), text[left:len(text.rstrip())]))
    return spans


def _clauses(start: int, sentence: str) -> list[tuple[int, int, str]]:
    clauses = []
    cursor = 0
    for match in re.finditer(r"\s+(?:but|however)\s+|;", sentence, re.I):
        part = sentence[cursor:match.start()]
        left = cursor + len(part) - len(part.lstrip())
        right = match.start() - (len(part) - len(part.rstrip()))
        if right > left:
            clauses.append((start + left, start + right, sentence[left:right]))
        cursor = match.end()
    part = sentence[cursor:]
    left = cursor + len(part) - len(part.lstrip())
    if part.strip():
        clauses.append((start + left, start + len(sentence.rstrip()), sentence[left:len(sentence.rstrip())]))
    return clauses


def _segment(clause: str, position: int) -> tuple[int, int]:
    """Bounds of the depth-0 segment of `clause` containing `position`."""
    depth = 0
    breaks = [0]
    for match in SEGMENT_BREAK_RE.finditer(clause):
        depth = clause.count("(", 0, match.start()) - clause.count(")", 0, match.start())
        if depth == 0:
            breaks += [match.start(), match.end()]
    breaks.append(len(clause))
    pairs = [(breaks[i], breaks[i + 1]) for i in range(0, len(breaks) - 1, 2)]
    for left, right in pairs:
        if left <= position < right:
            return left, right
    return 0, len(clause)


def _qualifier_state(text: str) -> str | None:
    if UNAVAILABLE_RE.search(text) and not NORMAL_RE.search(text):
        return None
    abnormal, normal = bool(ABNORMAL_RE.search(text)), bool(NORMAL_RE.search(text))
    if abnormal and normal:
        return "conflict"
    return "abnormal" if abnormal else "normal" if normal else None


def _mention_state(test: str, clause: str, clause_start: int, match: re.Match[str]) -> tuple[str, str]:
    """State of one test mention: printed value vs range, then its own words, then the clause."""
    seg_left, seg_right = _segment(clause, match.start())
    segment = clause[seg_left:seg_right]
    labs = [lab for lab in find_labs(segment, test) if lab.state != "unknown"]
    if labs:
        return ("normal" if labs[0].state == "normal" else "abnormal"), labs[0].basis
    own = _qualifier_state(segment)
    if own in {"abnormal", "normal"}:
        return own, "qualifier"
    if own == "conflict":
        return "unclear", "conflicting qualifiers"
    # Bare list item ("TSH, prolactin and FSH are normal"): use the rest of the clause.
    if UNAVAILABLE_RE.search(clause):
        return "unclear", "not available"
    rest = _qualifier_state(clause[match.end():])
    if rest in {"abnormal", "normal"}:
        return rest, "shared qualifier"
    return "unclear", "no value or qualifier"


def _test_mentions(narrative: str, test: str) -> list[dict[str, Any]]:
    mentions = []
    for sentence_start, _, sentence in _sentences(narrative):
        for start, end, clause in _clauses(sentence_start, sentence):
            for match in re.finditer(ANALYTES[test], clause, re.I):
                state, basis = _mention_state(test, clause, start, match)
                mentions.append({"state": state, "basis": basis, "text": clause, "start": start, "end": end})
    return mentions


def _combine(mentions: list[dict[str, Any]]) -> str:
    states = {item["state"] for item in mentions}
    if "abnormal" in states:
        return "abnormal"
    if states == {"normal"}:
        return "normal"
    return "unclear" if mentions else "missing"


def _negated(narrative: str, start: int) -> bool:
    """True when a finding sits inside a negated phrase or list: "no acne, moon face or buffalo hump"."""
    sentence_start = max(narrative.rfind(".", 0, start), narrative.rfind(";", 0, start)) + 1
    prefix = narrative[sentence_start:start]
    negations = list(NEGATION_RE.finditer(prefix))
    if not negations:
        return False
    return not NEGATION_RESET_RE.search(prefix[negations[-1].end():])


def _is_finding(narrative: str, match: re.Match[str]) -> bool:
    """Not negated before ("no galactorrhoea") or after ("galactorrhoea is absent"), and about the patient."""
    return not _negated(narrative, match.start()) and not not_a_patient_finding(narrative, match.start(), match.end())


def _flag(kind: str, narrative: str, start: int, end: int) -> dict[str, Any]:
    return {"kind": kind, "text": narrative[start:end], "start": start, "end": end}


def _cluster_flag(kind: str, narrative: str, spans: list[tuple[int, int]]) -> dict[str, Any]:
    """A flag raised by several separate features: each feature keeps its own exact span.

    There is no single contiguous span, so the flag has no start/end; `text` joins the
    feature quotes for display and `features` holds the verifiable offsets.
    """
    features = [{"text": narrative[s:e], "start": s, "end": e} for s, e in sorted(set(spans))]
    return {"kind": kind, "text": " … ".join(f["text"] for f in features), "features": features}


def _flag_position(flag: dict[str, Any]) -> tuple[int, int, str]:
    """Sort key: a cluster flag sorts by its first feature."""
    anchor = flag["features"][0] if "features" in flag else flag
    return anchor["start"], anchor["end"], flag["kind"]


def _first_feature(narrative: str, pattern: str) -> re.Match[str] | None:
    return next((m for m in re.finditer(pattern, narrative, re.I) if _is_finding(narrative, m)), None)


def assess_exclusions(narrative: str) -> dict[str, Any]:
    """Assess only exclusion information explicitly documented in narrative text."""
    routine: dict[str, dict[str, Any]] = {}
    for test in ROUTINE_TESTS:
        mentions = _test_mentions(narrative, test)
        routine[test] = {"state": _combine(mentions), "evidence": mentions}

    # TSH screens for thyroid disease; an out-of-range free T4 means it is not excluded even when
    # TSH itself is inside its range (central hypothyroidism).
    free_t4 = [lab for lab in find_labs(narrative, "free T4") if lab.state in {"high", "low"}]
    if free_t4 and routine["TSH"]["state"] != "abnormal":
        lab = free_t4[0]
        routine["TSH"]["evidence"].append({"state": "abnormal", "basis": f"free T4 {lab.basis}",
                                           "text": lab.text, "start": lab.start, "end": lab.end})
        routine["TSH"]["state"] = "abnormal"

    red_flags = []
    for kind, pattern in RED_FLAG_PATTERNS:
        for match in re.finditer(pattern, narrative, re.I):
            if _is_finding(narrative, match):
                red_flags.append(_flag(kind, narrative, match.start(), match.end()))
    for lab in find_labs(narrative, "testosterone"):
        ratio = lab.times_upper_limit
        if lab.state == "high" and ratio is not None and ratio >= 2:
            red_flags.append(_flag("marked_androgen_elevation", narrative, lab.start, lab.end))
    for lab in find_labs(narrative, "cortisol"):
        if lab.state == "high":
            red_flags.append(_flag("cortisol_excess", narrative, lab.start, lab.end))

    cushing = [m for m in (_first_feature(narrative, p) for p in CUSHING_FEATURES) if m]
    bp = next((m for m in BP_RE.finditer(narrative) if int(m.group("sys")) >= 140 or int(m.group("dia")) >= 90), None)
    if bp and not any(re.search(r"hypertension", m.group(0), re.I) for m in cushing):
        cushing.append(bp)
    hypothalamic = [m for m in (_first_feature(narrative, p) for p in HYPOTHALAMIC_FEATURES) if m]
    low_lh = next((lab for lab in find_labs(narrative, "LH") if lab.state == "low"), None)
    for kind, features, extra in (("cushing_feature_cluster", cushing, None),
                                  ("hypothalamic_feature_cluster", hypothalamic, low_lh)):
        spans = [(m.start(), m.end()) for m in features]
        if extra is not None and not any(re.search(r"\bLH\b", m.group(0)) for m in features):
            spans.append((extra.start, extra.end))
        if len(spans) >= 2:
            red_flags.append(_cluster_flag(kind, narrative, spans))

    abnormal_tests = [name for name, item in routine.items() if item["state"] == "abnormal"]
    missing_tests = [name for name, item in routine.items() if item["state"] != "normal"]
    if abnormal_tests or red_flags:
        state = "alternative_diagnosis_must_be_excluded"
        rationale = "Explicit abnormal exclusion testing or textual red-flag features require evaluation of an alternative diagnosis."
    elif not missing_tests:
        state = "adequate"
        rationale = "All routine exclusion tests are explicitly documented as normal."
    else:
        state = "incomplete"
        rationale = "One or more routine exclusion tests are missing, unclear, or not explicitly normal."
    return {
        "state": state,
        "routine_tests": routine,
        "abnormal_tests": abnormal_tests,
        "missing_or_unclear_tests": missing_tests,
        "red_flags": sorted(red_flags, key=_flag_position),
        "rationale": rationale,
    }


def derive_overall_assessment(assessments: dict[str, Any], exclusions: dict[str, Any], evidence: list[Any],
                              adolescent: bool = False) -> dict[str, Any]:
    statuses = {key: assessment.status.value for key, assessment in assessments.items()}
    if adolescent:
        return _adolescent_overall(statuses, exclusions)
    supported = sum(value == "supported" for value in statuses.values())
    possible = supported + sum(value == "indeterminate" for value in statuses.values())
    if exclusions["state"] == "alternative_diagnosis_must_be_excluded":
        status = "alternative_diagnosis_must_be_excluded"
        rationale = "An explicit alternative-cause signal takes precedence over a PCOS overall conclusion."
    elif supported >= 2 and exclusions["state"] == "incomplete":
        status = "alternative_causes_not_excluded"
        rationale = "At least two criteria are supported, but routine alternative causes are not adequately excluded."
    elif supported >= 2:
        c3_aspects = {item.aspect for item in evidence if item.criterion == "C3" and item.polarity in {"positive", "negative"}}
        if {"ultrasound", "amh"}.issubset(c3_aspects):
            status = "pcos_criteria_met_with_testing_caution"
            rationale = "At least two criteria and exclusions are adequate; both ultrasound and AMH were used despite guidance to use one PCOM method."
        else:
            status = "pcos_criteria_met"
            rationale = "At least two criteria are supported and routine alternative causes are explicitly documented as normal."
    elif possible < 2:
        status = "pcos_criteria_not_met"
        rationale = "Fewer than two criteria are supported or could remain supported from unresolved information."
    else:
        status = "indeterminate"
        rationale = "Unresolved criterion information could change the two-of-three assessment."
    return {
        "status": status,
        "rationale": rationale,
        "criterion_statuses": statuses,
        "supported_criteria_count": supported,
        "possible_criteria_count": possible,
        "exclusion_state": exclusions["state"],
        "source": "deterministic_text_only_policy",
    }


def _adolescent_overall(statuses: dict[str, str], exclusions: dict[str, Any]) -> dict[str, Any]:
    """2023 guideline, adolescents: both ovulatory dysfunction (C1) and hyperandrogenism (C2) are
    required; ultrasound and AMH are not used, so C3 cannot count towards the diagnosis."""
    required = (statuses["C1"], statuses["C2"])
    supported = sum(value == "supported" for value in required)
    possible = supported + sum(value == "indeterminate" for value in required)
    if exclusions["state"] == "alternative_diagnosis_must_be_excluded":
        status = "alternative_diagnosis_must_be_excluded"
        rationale = "An explicit alternative-cause signal takes precedence over a PCOS overall conclusion."
    elif supported == 2 and exclusions["state"] == "incomplete":
        status = "alternative_causes_not_excluded"
        rationale = "Adolescent: C1 and C2 are both supported, but routine alternative causes are not adequately excluded."
    elif supported == 2:
        status = "pcos_criteria_met"
        rationale = "Adolescent: C1 and C2 are both supported and routine alternative causes are documented as normal."
    elif possible < 2:
        status = "pcos_criteria_not_met"
        rationale = "Adolescent: C1 and C2 are both required and at least one is unsupported; C3 cannot be used."
    else:
        status = "indeterminate"
        rationale = "Adolescent: C1 and C2 are both required and at least one is unresolved; C3 cannot be used."
    return {
        "status": status,
        "rationale": rationale,
        "criterion_statuses": statuses,
        "supported_criteria_count": supported,
        "possible_criteria_count": possible,
        "exclusion_state": exclusions["state"],
        "adolescent_rule": True,
        "source": "deterministic_text_only_policy",
    }
