"""Exclusion assessment and overall status, ported to the retrieval pipeline.

Pipeline tests run `run_assessment` against the Chroma-backed Retriever over the isolated
synthetic test index (conftest `retriever` fixture) instead of the keyword GuidelineStore.
"""
from pcos_agent.exclusions import assess_exclusions
from pcos_agent.extraction import extract_evidence
from pcos_agent.models import CriterionStatus
from pcos_agent.pipeline import run_assessment
from pcos_agent.validators import validate_overall_consistency


NORMAL_EXCLUSIONS = (
    "TSH, prolactin, 17-hydroxyprogesterone and FSH are within reference ranges."
)


def test_explicit_normal_routine_exclusions_are_adequate():
    result = assess_exclusions(NORMAL_EXCLUSIONS)
    assert result["state"] == "adequate"
    assert all(item["state"] == "normal" for item in result["routine_tests"].values())


def test_mentions_without_normal_results_are_not_adequate():
    result = assess_exclusions("TSH and prolactin were mentioned. 17-OHP and FSH are unavailable.")
    assert result["state"] == "incomplete"
    assert set(result["missing_or_unclear_tests"]) == {
        "TSH", "prolactin", "17-hydroxyprogesterone", "FSH"
    }


def test_clause_specific_results_do_not_taint_normal_tests():
    result = assess_exclusions(
        "TSH and prolactin are normal, but 17-hydroxyprogesterone and FSH are unavailable."
    )
    assert result["routine_tests"]["TSH"]["state"] == "normal"
    assert result["routine_tests"]["prolactin"]["state"] == "normal"
    assert result["routine_tests"]["17-hydroxyprogesterone"]["state"] == "unclear"
    assert result["routine_tests"]["FSH"]["state"] == "unclear"


def test_abnormal_exclusion_test_prioritizes_alternative_diagnosis(retriever, test_settings):
    trace = run_assessment(
        "A 28-year-old has irregular cycles and hirsutism. Prolactin is markedly elevated.",
        retriever, test_settings,
    )
    assert trace.exclusion_assessment["state"] == "alternative_diagnosis_must_be_excluded"
    assert trace.overall_assessment["status"] == "alternative_diagnosis_must_be_excluded"


def test_two_criteria_require_adequate_exclusions_for_overall_met(retriever, test_settings):
    met = run_assessment(
        f"A 28-year-old has irregular cycles and hirsutism. {NORMAL_EXCLUSIONS}",
        retriever, test_settings,
    )
    assert met.overall_assessment["status"] == "pcos_criteria_met"

    incomplete = run_assessment(
        "A 28-year-old has irregular cycles and hirsutism. TSH is normal.",
        retriever, test_settings,
    )
    assert incomplete.overall_assessment["status"] == "alternative_causes_not_excluded"


def test_positive_but_not_negative_pregnancy_text_is_a_red_flag():
    assert assess_exclusions("She has a positive pregnancy test.")["state"] == "alternative_diagnosis_must_be_excluded"
    result = assess_exclusions("Her pregnancy test is negative.")
    assert result["red_flags"] == []


def test_mfg_four_to_six_without_context_is_indeterminate(retriever, test_settings):
    trace = run_assessment("A 28-year-old has an mFG score of 4.", retriever, test_settings)
    assert trace.assessments["C2"].status == CriterionStatus.INDETERMINATE
    assert any(e.polarity == "uncertain" and e.aspect == "clinical" for e in trace.extracted_evidence)


def test_mfg_context_specific_threshold_can_support_c2(retriever, test_settings):
    trace = run_assessment(
        "A 28-year-old has an mFG score of 6 using the clinic threshold of 5.",
        retriever, test_settings,
    )
    assert trace.assessments["C2"].status == CriterionStatus.SUPPORTED


def test_generic_amh_interpretation_is_indeterminate(retriever, test_settings):
    for wording in ("AMH is high.", "AMH is normal."):
        trace = run_assessment(f"A 28-year-old has regular cycles. {wording}", retriever, test_settings)
        assert trace.assessments["C3"].status == CriterionStatus.INDETERMINATE
        assert any(e.polarity == "uncertain" and e.aspect == "amh" for e in trace.extracted_evidence)


def test_validated_assay_and_population_specific_amh_cutoff_is_determinate(retriever, test_settings):
    positive = run_assessment(
        "A 28-year-old has regular cycles. AMH exceeds the validated assay- and population-specific adult cutoff.",
        retriever, test_settings,
    )
    assert positive.assessments["C3"].status == CriterionStatus.SUPPORTED

    negative = run_assessment(
        "A 28-year-old has regular cycles. AMH is below the validated assay- and population-specific adult cutoff.",
        retriever, test_settings,
    )
    assert negative.assessments["C3"].status == CriterionStatus.UNSUPPORTED


def test_explicit_textual_ultrasound_limit_makes_count_indeterminate(retriever, test_settings):
    narrative = (
        "A 28-year-old has a transabdominal ultrasound reporting 21 follicles in one ovary "
        "without ovarian volume or technical details."
    )
    evidence = [e for e in extract_evidence(narrative) if e.criterion == "C3"]
    assert evidence
    assert {e.polarity for e in evidence} == {"uncertain"}
    trace = run_assessment(narrative, retriever, test_settings)
    assert trace.assessments["C3"].status == CriterionStatus.INDETERMINATE


def test_overall_validator_rejects_downstream_status_change(retriever, test_settings):
    trace = run_assessment(
        f"A 28-year-old has irregular cycles and hirsutism. {NORMAL_EXCLUSIONS}",
        retriever, test_settings,
    )
    trace.overall_assessment["status"] = "pcos_criteria_not_met"
    result = validate_overall_consistency(trace)
    assert not result.passed
    assert "requiring pcos_criteria_met" in result.errors[0]
