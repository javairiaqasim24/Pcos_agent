"""The three-state criterion policy and deterministic exclusion logic are unchanged."""
from pcos_agent.exclusions import assess_exclusions
from pcos_agent.extraction import extract_evidence
from pcos_agent.models import CriterionStatus
from pcos_agent.reasoning import status_from_evidence

EXCLUSIONS_NORMAL = "TSH is normal. Prolactin is normal. 17-OHP is normal. FSH is normal."


def statuses(text):
    evidence = extract_evidence(text)
    return {c: status_from_evidence(c, [e for e in evidence if e.criterion == c])[0] for c in ("C1", "C2", "C3")}


def test_three_state_policy():
    s = statuses("A 28-year-old has irregular cycles and hirsutism; ultrasound has not been performed.")
    assert s == {"C1": CriterionStatus.SUPPORTED, "C2": CriterionStatus.SUPPORTED, "C3": CriterionStatus.INDETERMINATE}


def test_silence_is_not_negative():
    assert set(statuses("A 30-year-old attends clinic.").values()) == {CriterionStatus.INDETERMINATE}


def test_c2_requires_both_pathways_negative():
    assert statuses("No hirsutism.")["C2"] == CriterionStatus.INDETERMINATE
    assert statuses("No hirsutism. Total testosterone is normal.")["C2"] == CriterionStatus.UNSUPPORTED


def test_numeric_thresholds():
    assert statuses("Cycles every 40 to 60 days.")["C1"] == CriterionStatus.SUPPORTED
    assert statuses("24 follicles in the right ovary.")["C3"] == CriterionStatus.SUPPORTED
    assert statuses("mFG score 5.")["C2"] == CriterionStatus.INDETERMINATE


def test_exclusion_states():
    assert assess_exclusions(EXCLUSIONS_NORMAL)["state"] == "adequate"
    assert assess_exclusions("TSH is normal.")["state"] == "incomplete"
    assert assess_exclusions("Prolactin is elevated.")["state"] == "alternative_diagnosis_must_be_excluded"
    assert assess_exclusions("Sudden virilization.")["red_flags"][0]["kind"] == "rapid_virilization"
