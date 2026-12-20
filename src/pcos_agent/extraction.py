from __future__ import annotations

import re
from dataclasses import dataclass

from .labs import find_labs
from .models import Evidence
from .negation import attributed_to_other, negated_after


@dataclass(frozen=True)
class PatternSpec:
    criterion: str
    polarity: str
    aspect: str
    pattern: str


PATTERNS = (
    PatternSpec("C1", "positive", "ovulation", r"\b(?:irregular|infrequent)\s+(?:menstrual\s+)?(?:cycles?|periods?|menses|menstruation)\b"),
    PatternSpec("C1", "positive", "ovulation", r"\b(?:became|become|becoming)\s+(?:irregular|infrequent|less frequent)\b|\b(?:cycles?|periods?|menses|menstruation)\s+(?:has|have|had)\s+been\s+(?:irregular|infrequent)\b"),
    PatternSpec("C1", "positive", "ovulation", r"\bmenses\s+(?:have|has|had)\s+not\s+returned\b|\b(?:has|have|had)\s+had\s+no\s+(?:menses|periods?|menstruation)\b|\babsent\s+(?:menses|periods?|menstruation)\b|\b(?:menses|periods?|menstruation)\s+(?:ceased|stopped)\b"),
    PatternSpec("C1", "positive", "ovulation", r"\boligo(?:menorrh(?:ea|oea)|-?ovulation)\b|\bamenorrh(?:ea|oea)\b|\banovulat\w*\b"),
    PatternSpec("C1", "positive", "ovulation", r"\b(?:five|six|seven|[0-7])\s+(?:menstrual\s+)?cycles?\s+(?:per|in (?:the )?(?:last|past))\s+(?:year|12 months)\b"),
    PatternSpec("C1", "positive", "ovulation", r"\b(?:periods?|cycles?)\s+(?:stopped|have stopped)\b|\bmissed\s+(?:menstrual\s+)?periods?\b"),
    PatternSpec("C1", "positive", "ovulation", r"\bprogesterone\b[^.]{0,80}\b(?:confirm(?:s|ed|ing)?|consistent with)\s+anovulation\b"),
    PatternSpec("C1", "negative", "ovulation", r"\b(?:regular|predictable)\s+(?:menstrual\s+)?(?:\d{1,2}[- ]day\s+)?(?:cycles?|periods?)\b"),
    PatternSpec("C1", "negative", "ovulation", r"\b(?:cycles?|periods?)\s+(?:are|were)\s+regular\b"),
    PatternSpec("C1", "negative", "ovulation", r"\bprogesterone\b[^.]{0,80}\b(?:confirm(?:s|ed|ing)?|consistent with)\s+(?:normal\s+)?ovulation\b"),
    PatternSpec("C1", "uncertain", "ovulation", r"\bmonthly\s+(?:cycles?|periods?)\b"),

    PatternSpec("C2", "negative", "criterion", r"\bno\s+(?:clinical\s+or\s+biochemical|clinical\s+and\s+biochemical)\s+hyperandrogenism\b"),
    PatternSpec("C2", "negative", "criterion", r"\bno\s+hirsutism\s+(?:or|and)\s+biochemical\s+hyperandrogenism\b"),
    PatternSpec("C2", "negative", "criterion", r"\bno\s+hyperandrogenism\b"),
    PatternSpec("C2", "positive", "clinical", r"\bhirsutism\b|\bclinical\s+hyperandrogenism\b|\b(?:coarse|terminal)\s+(?:facial|chin|chest|body)\s+hair\b"),
    PatternSpec("C2", "positive", "biochemical", r"\bbiochemical\s+hyperandrogenism\b|\b(?:elevated|high|above (?:the )?(?:laboratory )?reference range)\s+(?:total\s+|free\s+)?testosterone\b"),
    PatternSpec("C2", "positive", "biochemical", r"\b(?:total\s+|free\s+)?testosterone\s+(?:is\s+)?(?:elevated|high|above (?:the )?(?:laboratory )?(?:upper limit|reference range))\b"),
    PatternSpec("C2", "positive", "biochemical", r"\b(?:free androgen index|calculated free testosterone)\s+(?:is\s+)?(?:elevated|high|above (?:the )?(?:laboratory )?reference range)\b"),
    PatternSpec("C2", "positive", "clinical", r"\b(?:coarse|terminal|dark|black)(?:,?\s+(?:coarse|terminal|dark|black))?\s+hair\s+(?:(?:is|was)\s+(?:present|seen|noted)\s+)?(?:on|over)\s+(?:the\s+)?(?:upper\s+lip|lip|chin|jaw|face|chest|(?:lower\s+)?(?:abdominal\s+)?midline|abdomen|back|areolae?|breasts?|thighs?)\b"),
    PatternSpec("C2", "negative", "biochemical", r"\b(?:serum\s+)?androgens?(?:\s+levels?)?\s+(?:are|were|is|was)\s+(?:all\s+)?(?:normal|within (?:the )?(?:laboratory )?(?:female )?reference ranges?)\b"),
    PatternSpec("C2", "negative", "clinical", r"\b(?:no|denies?)\s+(?:visible\s+)?hirsutism\b|\b(?:no|denies?)\s+(?:unwanted\s+)?(?:excess\s+)?(?:terminal\s+)?hair(?:\s+growth)?\b"),
    PatternSpec("C2", "negative", "clinical", r"\bno\s+clinical\s+hyperandrogenism\b"),
    PatternSpec("C2", "negative", "biochemical", r"\bno\s+biochemical\s+hyperandrogenism\b"),
    PatternSpec("C2", "negative", "biochemical", r"\b(?:normal|not elevated|within (?:the )?(?:laboratory )?(?:female )?reference ranges?)\s+(?:validated\s+|LC-MS/MS\s+)?(?:total\s+and\s+(?:calculated\s+)?free\s+|total\s+|free\s+)?testosterone\b"),
    PatternSpec("C2", "negative", "biochemical", r"\b(?:total\s+|free\s+)?testosterone\s+(?:is|are)\s+(?:normal|not elevated|within (?:the )?(?:laboratory )?(?:female )?reference ranges?)\b"),
    PatternSpec("C2", "negative", "biochemical", r"\btotal\s+and\s+(?:calculated\s+)?free\s+testosterone\s+(?:is|are)\s+within\s+(?:the\s+)?(?:laboratory\s+)?(?:female\s+)?reference ranges?\b"),
    PatternSpec("C2", "negative", "biochemical", r"\b(?:normal|not elevated)\s+(?:validated\s+)?androgens?\b"),
    PatternSpec("C2", "negative", "criterion", r"\bnormal\s+(?:clinical\s+and\s+biochemical\s+)?androgen\s+assessment\b"),

    PatternSpec("C3", "negative", "criterion", r"\bno\s+polycystic\s+ovarian\s+morphology\b|\bno\s+PCOM\b"),
    PatternSpec("C3", "positive", "ultrasound", r"\bpolycystic\s+ovar(?:y|ies|ian morphology)\b|\bPCOM\b|\bpolycystic\s+(?:appearance|morphology)\s+of\s+(?:both|the|each)\s+ovar(?:y|ies)\b"),
    PatternSpec("C3", "negative", "ultrasound", r"\bnormal\s+ovarian\s+morphology\b|\bovaries\s+appear\s+normal\b"),
    PatternSpec("C3", "uncertain", "amh", r"\b(?:elevated|high|normal|not elevated)\s+AMH\b|\bAMH\s+(?:is\s+)?(?:elevated|high|normal|not elevated)\b|\banti[- ]m[uü]llerian hormone\s+(?:is\s+)?(?:elevated|high|normal|not elevated)\b"),
    PatternSpec("C3", "positive", "amh", r"\bAMH\s+(?:exceeds|is above)\s+(?:the\s+)?(?:validated\s+)?assay[- ]*and[- ]*population[- ]specific\s+(?:adult\s+)?cutoff\b"),
    PatternSpec("C3", "negative", "amh", r"\bAMH\s+(?:is\s+)?below\s+(?:the\s+)?(?:validated\s+)?assay[- ]*and[- ]*population[- ]specific\s+(?:adult\s+)?cutoff\b"),
)

CYCLE_INTERVAL_RE = re.compile(r"\bcycles?\s+(?:(?:are|were)\s+)?(?:exactly\s+)?every\s+(?P<low>\d{1,3})(?:\s*(?:to|–|-|through)\s*(?P<high>\d{1,3}))?\s+days?\b", re.IGNORECASE)
# "cycles of 28 to 120 days", "irregular at 40-60 day intervals", "cycle length 30-90 days".
CYCLE_RANGE_RE = re.compile(
    r"\b(?:cycles?|cycle length|intervals?)\s+(?:(?:of|lasting|ranging from|between)\s+)?(?P<low>\d{1,3})(?:\s*(?:to|–|-|and)\s*(?P<high>\d{1,3}))?\s+days?\b"
    r"|\b(?P<low2>\d{1,3})\s*(?:to|–|-)\s*(?P<high2>\d{1,3})[- ]day\s+(?:intervals?|cycles?)\b",
    re.IGNORECASE,
)
FOLLICLE_RE = re.compile(r"\b(?P<count>\d{1,3})\s+(?:(?:small|antral)\s+)*follicles?(?:\s+measuring\s+[\d.]+\s*(?:-|–|to)\s*[\d.]+\s*mm)?\s+(?:(?:in|within)\s+(?:the\s+)?(?:right|left|one|either)\s+ovary|(?:in\s+)?each\s+ovary|per\s+ovary)\b", re.IGNORECASE)
OVARIAN_VOLUME_RE = re.compile(r"\b(?:ovarian\s+volume(?:\s+of|\s+is|\s+exactly)?|(?:right|left)\s+ovarian\s+volume)\s+(?P<volume>\d+(?:\.\d+)?)\s*mL\b", re.IGNORECASE)
VOLUME_PHRASE_RE = re.compile(r"\b(?P<volume>\d+(?:\.\d+)?)\s*mL\s+(?:ovarian\s+)?volumes?\b|\b(?:ovarian\s+)?volumes?\s+(?:of|are)\s+(?P<after>\d+(?:\.\d+)?)\s*mL\b|\b(?:ovarian\s+)?volumes?\s+(?:are\s+)?below\s+(?P<below>\d+(?:\.\d+)?)\s*mL\b", re.IGNORECASE)
MFG_RE = re.compile(r"\b(?:modified\s+Ferriman[- ]Gallwey|mFG)(?:\s+score)?\s+(?:is|of|=)?\s*(?P<score>\d+)\b", re.IGNORECASE)


def _negated(narrative: str, start: int) -> bool:
    prefix = narrative[max(0, start - 70):start]
    local = re.split(r"\b(?:and|but|however)\b|[,;]", prefix, flags=re.IGNORECASE)[-1]
    return bool(re.search(r"\b(?:no|not|without|denies?|negative\s+for|absence\s+of|free\s+of)\b[^.;]{0,65}$",
                          local, re.IGNORECASE))


def _ultrasound_limited(narrative: str, match: re.Match[str]) -> bool:
    sentence_start = max(narrative.rfind(".", 0, match.start()) + 1, 0)
    sentence_end = narrative.find(".", match.end())
    sentence_end = len(narrative) if sentence_end < 0 else sentence_end
    context = narrative[sentence_start:sentence_end]
    general_limit = re.search(
        r"\b(?:inadequate|poor)\s+image quality\b|\b(?:without|no)\s+(?:standardized\s+)?(?:follicle counts?|ovarian volumes?|route|technical details?)\b|\b(?:included|containing)\s+a\s+dominant\s+follicle\b|\bcount\s+included\s+a\s+dominant\s+follicle\b",
        context,
        re.I,
    )
    transabdominal_count = "follicle" in match.group(0).lower() and bool(re.search(r"\btransabdominal\b", context, re.I))
    return bool(general_limit or transabdominal_count)


def _append(evidence: list[Evidence], criterion: str, polarity: str, aspect: str, match: re.Match[str], narrative: str) -> None:
    if criterion == "C3" and aspect == "ultrasound" and _ultrasound_limited(narrative, match):
        polarity = "uncertain"
    _append_span(evidence, criterion, polarity, aspect, match.start(), match.end(), narrative)


def _append_span(evidence: list[Evidence], criterion: str, polarity: str, aspect: str, start: int, end: int, narrative: str) -> None:
    if attributed_to_other(narrative, start):  # "her sister has irregular periods" is not about the patient
        return
    key = (criterion, polarity, aspect, start, end)
    if any((e.criterion, e.polarity, e.aspect, e.start, e.end) == key for e in evidence):
        return
    exact = narrative[start:end]
    evidence.append(Evidence(criterion, polarity, exact, exact, start, end, True, aspect))


HISTORY_MARKER_RE = re.compile(r"\b(?:until|previously|initially|used to|formerly|at first|originally)\b", re.IGNORECASE)
PAST_TENSE_RE = re.compile(r"\b(?:were|was|had been)\b", re.IGNORECASE)
AGE_RE = re.compile(r"\b(?P<age>\d{1,2})[- ]year[- ]old\b|\b(?:aged|age\s*(?:is|:|=|of)?)\s*(?P<age2>\d{1,2})\b", re.IGNORECASE)
RELATIVE_AFTER_RE = re.compile(r"\s+(?:[\w-]+\s+)?(?:mother|sisters?|aunts?|grandmothers?|daughters?|cousins?|father|brothers?|twin|relatives?|niece)\b", re.IGNORECASE)
# "menarche at age 12", "regular until age 26": an age at an event, not the patient's current age.
EVENT_AGE_PREFIX_RE = re.compile(r"\b(?:at|from|since|by|until|till|before|after|when)\s+(?:the\s+)?$", re.IGNORECASE)
MENARCHE_RE = re.compile(
    r"\bmenarche\s*(?:[:=]\s*|(?:was\s+|occurred\s+)?(?:at\s+)?(?:the\s+)?(?:age\s+(?:of\s+)?)?)(?P<age>\d{1,2})\b(?!\s*(?:years?|months?)\b)",
    re.IGNORECASE,
)
_NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
_NUM = r"\d{1,2}(?:\.\d)?|one|two|three|four|five|six|seven|eight|nine|ten"
YEARS_POST_MENARCHE_RE = re.compile(
    rf"\b(?P<n>{_NUM})\s+(?P<unit>years?|months?)\s+(?:post[- ]?menarche|after\s+(?:her\s+)?menarche|since\s+(?:her\s+)?menarche)\b"
    rf"|\bmenarche\s+(?:was\s+|occurred\s+)?(?P<n2>{_NUM})\s+years?\s+ago\b"
    r"|\b(?P<lt1>less\s+than\s+(?:a|one)\s+year|within\s+(?:the\s+)?(?:first\s+)?(?:a\s+|one\s+)?year)\s+(?:post[- ]?menarche|after\s+(?:her\s+)?menarche|since\s+(?:her\s+)?menarche|of\s+menarche)\b",
    re.IGNORECASE,
)


def _sentence_bounds(narrative: str, start: int, end: int) -> tuple[int, int]:
    left = max(narrative.rfind(".", 0, start), narrative.rfind(";", 0, start)) + 1
    stops = [i for i in (narrative.find(".", end), narrative.find(";", end)) if i >= 0]
    return left, min(stops) if stops else len(narrative)


def _historical_c1(evidence: list[Evidence], narrative: str) -> list[Evidence]:
    """Earlier regular cycles do not refute current ovulatory dysfunction.

    "Periods were regular until three years ago" or "cycles were regular for two years;
    from age 15 they became irregular" describe the past. Such negatives become
    uncertain 'history' evidence when the sentence marks them as past, or when they are
    in the past tense and positive C1 evidence follows later in the narrative.
    """
    positives = [e.start for e in evidence if e.criterion == "C1" and e.polarity == "positive"]
    result = []
    for item in evidence:
        if item.criterion == "C1" and item.polarity == "negative":
            left, right = _sentence_bounds(narrative, item.start, item.end)
            sentence = narrative[left:right]
            past = PAST_TENSE_RE.search(narrative[max(left, item.start - 30):item.end])
            if HISTORY_MARKER_RE.search(sentence) or (past and any(p > item.start for p in positives)):
                item = Evidence(item.criterion, "uncertain", item.statement, item.quote, item.start,
                                item.end, item.explicit, "history")
        result.append(item)
    return result


def current_age(narrative: str) -> int | None:
    """The patient's current age: the first stated age that is not the age at some event."""
    for match in AGE_RE.finditer(narrative):
        if match.group("age2") and EVENT_AGE_PREFIX_RE.search(narrative[max(0, match.start() - 40):match.start()]):
            continue
        if attributed_to_other(narrative, match.start()) or RELATIVE_AFTER_RE.match(narrative, match.end()):
            continue  # "whose mother is 45", "her 45-year-old mother"
        return int(match.group("age") or match.group("age2"))
    return None


def years_post_menarche(narrative: str) -> float | None:
    """Stated years since menarche, else current age minus age at menarche."""
    match = YEARS_POST_MENARCHE_RE.search(narrative)
    if match:
        if match.group("lt1"):
            return 0.5
        word = (match.group("n") or match.group("n2")).lower()
        value = float(_NUMBER_WORDS.get(word, 0) or word)
        return value / 12 if (match.group("unit") or "").lower().startswith("month") else value
    age, menarche = current_age(narrative), MENARCHE_RE.search(narrative)
    if age is not None and menarche is not None and age >= int(menarche.group("age")):
        return float(age - int(menarche.group("age")))
    return None


def is_adolescent(narrative: str) -> bool:
    """Under 18, or within 8 years of menarche (guideline: no ultrasound/AMH for PCOM)."""
    age, ypm = current_age(narrative), years_post_menarche(narrative)
    if age is None:
        return ypm is not None and ypm < 8
    return age < 18 or (ypm is not None and ypm < 8)


def cycle_polarity(low: int, high: int, ypm: float | None, adolescent: bool) -> str:
    """Polarity of a cycle length (2023 guideline, irregular cycles by years post-menarche).

    <1 year post-menarche irregular cycles are normal (pubertal transition); 1 to <3 years:
    <21 or >45 days; 3 years onward: <21 or >35 days.
    """
    if ypm is not None and ypm < 1:
        return "uncertain"
    if low < 21:
        return "positive"
    if adolescent and ypm is None:  # years post-menarche unknown: the 1-3 year >45-day limit may apply
        return "positive" if high > 45 else "uncertain" if high > 35 else "negative"
    if high > (45 if ypm is not None and ypm < 3 else 35):
        return "positive"
    return "negative"


def _pubertal_c1(evidence: list[Evidence], narrative: str, ypm: float | None) -> list[Evidence]:
    """Within the first year after menarche, irregular cycles are part of the pubertal transition."""
    if ypm is None or ypm >= 1:
        return evidence
    return [
        Evidence(e.criterion, "uncertain", e.statement, e.quote, e.start, e.end, e.explicit, "pubertal")
        if e.criterion == "C1" and e.polarity in {"positive", "negative"} else e
        for e in evidence
    ]


def _adolescent_c3(evidence: list[Evidence], narrative: str) -> list[Evidence]:
    if not is_adolescent(narrative):
        return evidence
    return [
        Evidence(e.criterion, "uncertain", e.statement, e.quote, e.start, e.end, e.explicit, e.aspect)
        if e.criterion == "C3" and e.polarity in {"positive", "negative"} else e
        for e in evidence
    ]


def extract_evidence(narrative: str) -> list[Evidence]:
    """Extract explicit evidence with exact, end-exclusive narrative spans."""
    evidence: list[Evidence] = []
    ypm, adolescent = years_post_menarche(narrative), is_adolescent(narrative)
    for spec in PATTERNS:
        for match in re.finditer(spec.pattern, narrative, flags=re.IGNORECASE):
            if spec.polarity == "positive" and (_negated(narrative, match.start()) or negated_after(narrative, match.end())):
                continue
            _append(evidence, spec.criterion, spec.polarity, spec.aspect, match, narrative)

    interval_spans = []
    for match in CYCLE_INTERVAL_RE.finditer(narrative):
        low = int(match.group("low"))
        high = int(match.group("high") or low)
        interval_spans.append((match.start(), match.end()))
        _append(evidence, "C1", cycle_polarity(min(low, high), max(low, high), ypm, adolescent), "ovulation", match, narrative)
    for match in CYCLE_RANGE_RE.finditer(narrative):
        if any(s < match.end() and match.start() < e for s, e in interval_spans):
            continue
        low = int(match.group("low") or match.group("low2"))
        high = int(match.group("high") or match.group("high2") or low)
        if low < 15 or high > 365:  # not a cycle length
            continue
        _append(evidence, "C1", cycle_polarity(min(low, high), max(low, high), ypm, adolescent), "ovulation", match, narrative)
    # A testosterone value judged against the reference range printed beside it.
    for lab in find_labs(narrative, "testosterone"):
        if lab.state in {"high", "normal"}:
            _append_span(evidence, "C2", "positive" if lab.state == "high" else "negative", "biochemical",
                         lab.start, lab.end, narrative)
    for match in MFG_RE.finditer(narrative):
        score = int(match.group("score"))
        if score >= 7:
            _append(evidence, "C2", "positive", "clinical", match, narrative)
        elif score <= 3:
            _append(evidence, "C2", "negative", "clinical", match, narrative)
        else:
            sentence_start = narrative.rfind(".", 0, match.start()) + 1
            sentence_end = narrative.find(".", match.end())
            sentence_end = len(narrative) if sentence_end < 0 else sentence_end
            threshold = re.search(r"\bthreshold\s+(?:of|is)\s+(\d+)\b", narrative[sentence_start:sentence_end], re.IGNORECASE)
            if threshold and score >= int(threshold.group(1)):
                _append(evidence, "C2", "positive", "clinical", match, narrative)
            else:
                _append(evidence, "C2", "uncertain", "clinical", match, narrative)
    for match in FOLLICLE_RE.finditer(narrative):
        _append(evidence, "C3", "positive" if int(match.group("count")) >= 20 else "negative", "ultrasound", match, narrative)
    for regex in (OVARIAN_VOLUME_RE, VOLUME_PHRASE_RE):
        for match in regex.finditer(narrative):
            value = float(next(value for value in match.groupdict().values() if value is not None))
            polarity = "positive" if value >= 10 and match.groupdict().get("below") is None else "negative"
            _append(evidence, "C3", polarity, "ultrasound", match, narrative)
    evidence = _adolescent_c3(_pubertal_c1(_historical_c1(evidence, narrative), narrative, ypm), narrative)
    return sorted(evidence, key=lambda e: (e.start, e.end, e.criterion, e.polarity))


def detect_missing(narrative: str, evidence: list[Evidence], exclusions: dict | None = None) -> dict[str, list[str]]:
    present = {e.criterion for e in evidence}
    missing: dict[str, list[str]] = {"C1": [], "C2": [], "C3": []}
    if "C1" not in present:
        missing["C1"].append("Menstrual cycle interval/pattern or objective ovulation evidence")
    if "C2" not in present:
        missing["C2"].append("Clinical hirsutism assessment and/or validated androgen measurements")
    if "C3" not in present:
        missing["C3"].append("Adult ovarian ultrasound morphology or assay-specific AMH result")
    if current_age(narrative) is None:
        missing["C1"].append("Age and years post-menarche")
        missing["C3"].append("Age/adolescent status (AMH and ultrasound are not diagnostic in adolescents)")
    if exclusions is None:
        from .exclusions import assess_exclusions
        exclusions = assess_exclusions(narrative)
    if exclusions["state"] == "incomplete":
        detail = ", ".join(exclusions["missing_or_unclear_tests"])
        for key in missing:
            missing[key].append(f"Routine alternative-cause exclusions missing or unclear: {detail}")
    return missing
