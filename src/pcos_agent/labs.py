"""Read numeric lab results and compare them with the reference range written next to them.

Only what the narrative states is used: a value is classified against its own printed
reference range; a small set of fixed cut-offs applies only when no range is given.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

NUMBER = r"\d+(?:\.\d+)?"
# Analyte names; each matches only the analyte itself (e.g. "free T4" is not "T4" in "TSH").
ANALYTES = {
    "TSH": r"\bTSH\b|\bthyroid[- ]stimulating hormone\b",
    "free T4": r"\bfree\s+(?:T4|thyroxine)\b|\bFT4\b",
    "prolactin": r"\bprolactin\b|\bPRL\b",
    "17-hydroxyprogesterone": r"\b17[- ]?(?:alpha[- ]|α[- ]?)?(?:hydroxyprogesterone|OHP4?)\b",
    "FSH": r"\bFSH\b|\bfollicle[- ]stimulating hormone\b",
    "LH": r"\bLH\b|\bluteini[sz]ing hormone\b",
    "testosterone": r"\b(?:total\s+|free\s+)?testosterone\b",
    "cortisol": r"\b(?:morning\s+|AM\s+|serum\s+|plasma\s+)?cortisol\b",
    "estradiol": r"\b(?:o?estradiol|E2)\b",
}
# Words allowed between the analyte and its value, e.g. "TSH is markedly elevated at >1000 uU/mL
# (reference 0.4-4.8)". The gap may not cross a comma, "and" or "with", so a list such as
# "TSH, prolactin, 17-OHP and FSH are normal" never borrows a number from another analyte.
GAP = r"(?:(?!\band\b|\bwith\b)[^\d;(),.]){0,45}?"
VALUE_RE = re.compile(
    "^" + GAP
    + rf"(?P<cmp>[<>]\s*)?(?P<value>{NUMBER})(?![\d.])(?!\s*(?:-|–|to)\s*\d)\s*"
    + r"(?P<unit>[A-Za-zµμ/%]+(?:/[A-Za-z]+)?)?"
    + r"(?:\s*\((?P<ref>[^)]*)\))?",
    re.I,
)
RANGE_RE = re.compile(rf"(?:<\s*)?(?P<low>{NUMBER})\s*(?:-|–|to)\s*(?P<high>{NUMBER})")
UPPER_ONLY_RE = re.compile(rf"^\s*(?:reference(?:\s+range)?|normal(?:\s+range)?|NR|RR)?[\s,:]*<\s*(?P<high>{NUMBER})", re.I)
# Fixed cut-offs used only when no reference range is printed (units must match).
ABSOLUTE_LIMITS = {
    ("FSH", "iu/l"): (None, 25.0),  # menopausal-range FSH (ESHRE POI threshold)
    ("FSH", "miu/ml"): (None, 25.0),
    ("prolactin", "ng/ml"): (None, 25.0),
    ("prolactin", "ug/l"): (None, 25.0),
    ("prolactin", "µg/l"): (None, 25.0),
    ("prolactin", "miu/l"): (None, 530.0),
    ("prolactin", "µiu/ml"): (None, 530.0),
    ("prolactin", "uiu/ml"): (None, 530.0),
}


@dataclass(frozen=True)
class LabValue:
    analyte: str
    value: float
    comparator: str  # "", "<" or ">"
    unit: str
    low: float | None
    high: float | None
    state: str  # high | low | normal | unknown
    start: int
    end: int
    text: str
    reference: str = "none"  # printed | fixed_cutoff | none: where low/high came from

    @property
    def times_upper_limit(self) -> float | None:
        return self.value / self.high if self.high else None

    @property
    def basis(self) -> str:
        """Audit wording that names the limit actually used, e.g. "high vs printed reference 5-25"."""
        if self.reference == "printed":
            limits = f"{self.low:g}-{self.high:g}" if self.low is not None and self.high is not None else f"<{self.high:g}"
            return f"{self.state} vs printed reference {limits}"
        if self.reference == "fixed_cutoff":
            return f"{self.state} vs fixed cut-off >{self.high:g} {self.unit} (no reference range printed)"
        return f"{self.state}: no reference range printed"


def _classify(value: float, cmp: str, low: float | None, high: float | None) -> str:
    if high is not None and (value > high or (cmp == ">" and value >= high)):
        return "high"
    if low is not None and (value < low or (cmp == "<" and value <= low)):
        return "low"
    if high is None and low is None:
        return "unknown"
    return "normal"


def find_labs(text: str, analyte: str, offset: int = 0) -> list[LabValue]:
    """All values reported for `analyte` in `text`; positions are shifted by `offset`."""
    results = []
    for match in re.finditer(ANALYTES[analyte], text, re.I):
        tail = VALUE_RE.match(text[match.end():])
        if not tail:
            continue
        value = float(tail.group("value"))
        cmp = (tail.group("cmp") or "").strip()
        unit = (tail.group("unit") or "").replace("μ", "µ")
        low = high = None
        ref = tail.group("ref") or ""
        if (rng := RANGE_RE.search(ref)):
            low, high = float(rng.group("low")), float(rng.group("high"))
        elif (upper := UPPER_ONLY_RE.search(ref)):
            high = float(upper.group("high"))
        state = _classify(value, cmp, low, high)
        reference = "printed" if low is not None or high is not None else "none"
        if reference == "none" and (limits := ABSOLUTE_LIMITS.get((analyte, unit.lower()))):
            # A fixed cut-off can show a value is high; it cannot show the value is normal.
            low, high = limits
            state = "high" if _classify(value, cmp, low, high) == "high" else "unknown"
            reference = "fixed_cutoff"
        end = match.end() + tail.end()
        results.append(LabValue(
            analyte, value, cmp, unit, low, high, state,
            offset + match.start(), offset + end, text[match.start():end], reference,
        ))
    return results
