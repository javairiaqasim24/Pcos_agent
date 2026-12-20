"""Clause-scoped context checks shared by criterion extraction and exclusion red flags.

Two ways a matched finding can fail to be a positive finding about this patient:

* it is negated *after* the term ("Hirsutism was not present", "galactorrhoea: absent");
* it belongs to someone else ("family history of hirsutism", "her mother had polycystic ovaries").

Both checks stay inside the finding's own clause so that unrelated wording elsewhere in the
sentence cannot cancel a real finding.
"""
from __future__ import annotations

import re

# Text after a finding, up to the end of its clause.
_CLAUSE_END_RE = re.compile(r"[.;!?]|\b(?:but|however|although|though|whereas|while)\b", re.IGNORECASE)
_NEGATED_STATE = (
    # Bare adjectives only when they close the clause, so "and a negative pregnancy test" or
    # "and absent menses" do not negate the finding before them.
    r"(?:absent|negative)(?=\s*(?:$|\)|,|\b(?:on|at|in|bilaterally|clinically)\b))|"
    r"excluded|ruled\s+out|denied|"
    r"not\s+(?:present|seen|noted|observed|found|detected|identified|evident|visible|"
    r"demonstrated|reported|documented|confirmed|appreciated|shown)"
)
POSTFIX_NEGATION_RE = re.compile(
    # The finding's own state after a colon, dash or bracket: "Hirsutism: absent".
    r"^\s*(?:(?:[:=\-–]|\()\s*"
    # ...or the finding is one item of a short list sharing the state: "Hirsutism and acne were absent".
    r"|(?:\s*(?:,|\band\b|\bor\b)\s*[a-z][\w-]*(?:\s+[a-z][\w-]*){0,2})*\s+)"
    r"(?:(?:on|at)\s+(?:[\w-]+\s+){0,2}?(?:ultrasound|examination|exam|imaging|scan)\s+)?"
    r"(?:(?:is|was|were|are|has\s+been|have\s+been|remains?|remained)\s+)?"
    rf"(?:{_NEGATED_STATE})\b",
    re.IGNORECASE,
)

# Another person as the subject of the clause.
_RELATIVE = r"(?:mother|sisters?|aunts?|grandmothers?|daughters?|cousins?|father|brothers?|twin|relatives?|niece)"
ATTRIBUTION_RE = re.compile(
    rf"\bfamily\s+history\b|\bFHx?\b|\bfirst[- ]degree\s+relatives?\b|\b(?:maternal|paternal)\b"
    rf"|\b(?:her|patient'?s|the\s+patient'?s|whose)\s+(?:\w+\s+)?{_RELATIVE}\b"
    rf"|\b{_RELATIVE}\s+(?:has|had|have|with|was|were|is|are|also)\b",
    re.IGNORECASE,
)
# Wording that returns the clause to the patient herself.
_ATTRIBUTION_RESET_RE = re.compile(
    r"[.;]|\b(?:but|however|whereas|while)\b"
    r"|\b(?:and|,)\s*(?:she|her|the\s+patient)\b"
    r"|\b(?:she|herself|her\s+own|the\s+patient|patient\s+(?:has|reports|presents))\b"
    r"|\b(?:presents?|presenting|reports?|complains?|describes?)\b",
    re.IGNORECASE,
)


def negated_after(text: str, end: int) -> bool:
    """True when the finding ending at `end` is negated by the words that follow it in its clause."""
    tail = text[end:end + 100]
    stop = _CLAUSE_END_RE.search(tail)
    window = tail[:stop.start()] if stop else tail
    return bool(POSTFIX_NEGATION_RE.match(window))


def attributed_to_other(text: str, start: int) -> bool:
    """True when the finding starting at `start` sits in a clause whose subject is another person."""
    sentence_start = max(text.rfind(".", 0, start), text.rfind(";", 0, start)) + 1
    prefix = text[sentence_start:start]
    markers = list(ATTRIBUTION_RE.finditer(prefix))
    if not markers:
        return False
    return not _ATTRIBUTION_RESET_RE.search(prefix[markers[-1].end():])


def not_a_patient_finding(text: str, start: int, end: int) -> bool:
    return negated_after(text, end) or attributed_to_other(text, start)
