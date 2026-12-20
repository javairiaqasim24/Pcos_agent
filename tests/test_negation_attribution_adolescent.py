"""Regression tests for the pre-evaluation audit fixes (2026-12-20).

1. negation placed after the finding; 2. findings about other people; 3. cycles shorter than
21 days; 4. current age vs age at menarche; 5. adolescent C1+C2 requirement; 6. adolescent
cycle thresholds by years post-menarche. Wording is invented here and deliberately unlike the
synthetic and development case narratives.
"""
import pytest

from pcos_agent.exclusions import assess_exclusions, derive_overall_assessment
from pcos_agent.extraction import (
    current_age,
    cycle_polarity,
    detect_missing,
    extract_evidence,
    is_adolescent,
    years_post_menarche,
)
from pcos_agent.models import CriterionAssessment, CriterionStatus
from pcos_agent.negation import attributed_to_other, negated_after
from pcos_agent.reasoning import status_from_evidence

S, U, I = CriterionStatus.SUPPORTED, CriterionStatus.UNSUPPORTED, CriterionStatus.INDETERMINATE
NORMAL_EXCLUSIONS = " TSH, prolactin, 17-hydroxyprogesterone and FSH are normal."


def status(text, criterion):
    evidence = [e for e in extract_evidence(text) if e.criterion == criterion]
    return status_from_evidence(criterion, evidence)[0]


def positives(text, criterion):
    return [e.quote for e in extract_evidence(text) if e.criterion == criterion and e.polarity == "positive"]


def flags(text):
    return {f["kind"] for f in assess_exclusions(text)["red_flags"]}


def overall(text):
    evidence, exclusions = extract_evidence(text), assess_exclusions(text)
    assessments = {
        c: CriterionAssessment(c, c, status_from_evidence(c, [e for e in evidence if e.criterion == c])[0], "")
        for c in ("C1", "C2", "C3")
    }
    return derive_overall_assessment(assessments, exclusions, evidence, is_adolescent(text))


# --- 1. negation after the finding never becomes positive support -----------------------------

@pytest.mark.parametrize("text, criterion", [
    ("On review, hirsutism was not present.", "C2"),
    ("Hirsutism is absent.", "C2"),
    ("Hirsutism: absent.", "C2"),
    ("Hirsutism (absent) on inspection.", "C2"),
    ("Hirsutism and acne were not seen.", "C2"),
    ("Skin examination was negative for hirsutism.", "C2"),
    ("Polycystic ovarian morphology was not seen on the scan.", "C3"),
    ("Polycystic ovaries on transvaginal ultrasound were not demonstrated.", "C3"),
    ("Polycystic ovaries were excluded.", "C3"),
    ("Irregular cycles are denied.", "C1"),
    ("Amenorrhoea has been ruled out.", "C1"),
    ("Oligomenorrhoea was not reported.", "C1"),
])
def test_postfix_negation_is_not_positive_evidence(text, criterion):
    assert positives(text, criterion) == []
    assert status(text, criterion) != S


@pytest.mark.parametrize("text, criterion, quote", [
    ("She has hirsutism and a negative pregnancy test.", "C2", "hirsutism"),
    ("She has hirsutism and absent menses.", "C2", "hirsutism"),
    ("She has hirsutism and absent menses.", "C1", "absent menses"),
    ("Hirsutism is present, but acne is absent.", "C2", "Hirsutism"),
    ("Polycystic ovarian morphology is seen; the endometrium was not thickened.", "C3", "Polycystic ovarian morphology"),
])
def test_negation_elsewhere_in_the_sentence_does_not_cancel_a_finding(text, criterion, quote):
    assert quote in positives(text, criterion)


def test_postfix_negated_red_flags_are_not_raised():
    assert flags("Galactorrhoea is absent. Clitoromegaly was not present. Cushing syndrome was ruled out.") == set()
    assert flags("Galactorrhoea is present on expression.") == {"galactorrhea"}


def test_negated_after_helper():
    text = "Hirsutism: absent."
    assert negated_after(text, len("Hirsutism"))
    assert not negated_after("Hirsutism is marked.", len("Hirsutism"))


# --- 2. findings about other people are not the patient's ------------------------------------

@pytest.mark.parametrize("text, criterion", [
    ("There is a family history of hirsutism.", "C2"),
    ("Her mother had polycystic ovaries.", "C3"),
    ("Her older sister has irregular periods.", "C1"),
    ("A first-degree relative has oligomenorrhoea.", "C1"),
    ("Maternal aunt with amenorrhoea.", "C1"),
])
def test_relatives_findings_are_ignored(text, criterion):
    assert extract_evidence(text) == [] or all(e.criterion != criterion for e in extract_evidence(text))


@pytest.mark.parametrize("text, criterion, expected", [
    ("Her sister has irregular periods; her own cycles are regular.", "C1", U),
    ("Her mother had PCOS and she has irregular cycles.", "C1", S),
    ("With a family history of diabetes, she presents with hirsutism.", "C2", S),
    ("Her sister's cycles are regular, but she reports oligomenorrhoea.", "C1", S),
])
def test_attribution_returns_to_patient(text, criterion, expected):
    assert status(text, criterion) == expected


def test_relatives_red_flags_are_ignored():
    assert flags("Family history of Cushing syndrome. Her mother had an adrenal tumour.") == set()
    assert attributed_to_other("Her mother had galactorrhoea.", len("Her mother had "))


# --- 3. cycles shorter than 21 days are irregular ----------------------------------------------

@pytest.mark.parametrize("text", [
    "A 31-year-old bleeds with cycles every 17 days.",
    "A 31-year-old has cycles of 15 to 19 days.",
    "A 31-year-old has cycles every 19 to 24 days.",
])
def test_short_cycles_support_c1(text):
    assert status(text, "C1") == S


def test_adult_normal_and_long_cycles_unchanged():
    assert status("A 31-year-old has cycles every 21 to 35 days.", "C1") == U
    assert status("A 31-year-old has cycles every 36 days.", "C1") == S


# --- 4. current age is not the age at menarche or another event --------------------------------

def test_menarche_age_mentioned_first_is_not_current_age():
    text = "Menarche at age 11. She is now a 32-year-old teacher with polycystic ovarian morphology."
    assert current_age(text) == 32
    assert years_post_menarche(text) == 21
    assert not is_adolescent(text)
    assert status(text, "C3") == S


def test_other_event_ages_are_skipped():
    assert current_age("Cycles were regular until age 20; she is a 29-year-old.") == 29
    assert current_age("Her 52-year-old mother has diabetes. She is a 27-year-old nurse.") == 27
    assert current_age("Woman aged 24 with irregular cycles.") == 24


def test_aged_is_recognised_as_stated_age():
    text = "Woman aged 24 with irregular cycles."
    assert not any("Age and years post-menarche" in m for m in detect_missing(text, extract_evidence(text))["C1"])


def test_years_post_menarche_phrasings():
    assert years_post_menarche("Two years after menarche.") == 2
    assert years_post_menarche("Menarche occurred 4 years ago.") == 4
    assert years_post_menarche("Six months after menarche.") == pytest.approx(0.5)
    assert years_post_menarche("A 14-year-old; menarche at 12.") == 2


# --- 5. adolescents need both C1 and C2 --------------------------------------------------------

def test_adolescent_c1_without_c2_is_not_met_despite_pcom():
    text = ("A 16-year-old has irregular cycles. No hirsutism and normal testosterone. "
            "Polycystic ovarian morphology was reported." + NORMAL_EXCLUSIONS)
    result = overall(text)
    assert result["status"] == "pcos_criteria_not_met"
    assert result["adolescent_rule"] is True


def test_adolescent_c1_and_c2_is_met():
    assert overall("A 16-year-old has irregular cycles and hirsutism." + NORMAL_EXCLUSIONS)["status"] == "pcos_criteria_met"


def test_adolescent_with_unknown_c2_is_indeterminate():
    assert overall("A 16-year-old has irregular cycles." + NORMAL_EXCLUSIONS)["status"] == "indeterminate"


def test_adolescent_red_flag_still_takes_precedence():
    text = "A 16-year-old has irregular cycles, hirsutism and clitoromegaly." + NORMAL_EXCLUSIONS
    assert overall(text)["status"] == "alternative_diagnosis_must_be_excluded"


def test_adult_two_of_three_unchanged():
    assert overall("A 26-year-old has irregular cycles and polycystic ovarian morphology." + NORMAL_EXCLUSIONS)["status"] \
        == "pcos_criteria_met"


# --- 6. adolescent cycle thresholds by years post-menarche --------------------------------------

@pytest.mark.parametrize("low, high, ypm, adolescent, expected", [
    (40, 40, 0.5, True, "uncertain"),     # first year: pubertal transition
    (18, 18, 0.5, True, "uncertain"),
    (40, 40, 2, True, "negative"),        # 1 to <3 years: >45 days is irregular
    (50, 50, 2, True, "positive"),
    (18, 18, 2, True, "positive"),        # <21 days at any stage after the first year
    (40, 40, 4, True, "positive"),        # 3+ years: >35 days
    (40, 40, None, True, "uncertain"),    # adolescent, years post-menarche unknown
    (50, 50, None, True, "positive"),
    (30, 30, None, True, "negative"),
    (40, 40, None, False, "positive"),    # adult
])
def test_cycle_polarity_thresholds(low, high, ypm, adolescent, expected):
    assert cycle_polarity(low, high, ypm, adolescent) == expected


def test_adolescent_narrative_thresholds():
    assert status("A 14-year-old, menarche at 12, has cycles every 40 days.", "C1") == U
    assert status("A 14-year-old, menarche at 12, has cycles every 50 days.", "C1") == S
    assert status("A 17-year-old, menarche at 12, has cycles every 40 days.", "C1") == S
    assert status("A 15-year-old has cycles every 40 days.", "C1") == I


def test_first_year_after_menarche_irregularity_is_not_evidence():
    assert status("A 12-year-old, six months after menarche, has irregular periods.", "C1") == I
