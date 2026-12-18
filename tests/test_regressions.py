"""Polarity and threshold regressions, ported to the retrieval pipeline.

Pipeline tests run `run_assessment` against the Chroma-backed Retriever over the isolated
synthetic test index (conftest `retriever` fixture) instead of the keyword GuidelineStore;
the LLM test uses the conftest real-HTTP fake Ollama server instead of patching urlopen.
"""
import json
from dataclasses import replace

import pytest
from conftest import DIGEST

from pcos_agent.extraction import extract_evidence
from pcos_agent.models import CriterionStatus
from pcos_agent.pipeline import run_assessment
from pcos_agent.validators import validate_polarity_consistency


@pytest.mark.parametrize(
    ("narrative", "criterion", "expected_text"),
    [
        ("She has predictable 28-day cycles.", "C1", "predictable 28-day cycles"),
        ("She has regular 29-day cycles.", "C1", "regular 29-day cycles"),
        ("She has cycles exactly every 35 days.", "C1", "cycles exactly every 35 days"),
        ("There is no hirsutism.", "C2", "no hirsutism"),
        ("LC-MS/MS total testosterone is normal.", "C2", "total testosterone is normal"),
        ("Ultrasound shows normal ovarian morphology.", "C3", "normal ovarian morphology"),
        ("Ultrasound shows 19 follicles in each ovary.", "C3", "19 follicles in each ovary"),
        ("The ovarian volume is 9.9 mL.", "C3", "ovarian volume is 9.9 mL"),
    ],
)
def test_negative_evidence_regressions_have_exact_spans(narrative, criterion, expected_text):
    matches = [e for e in extract_evidence(narrative) if e.criterion == criterion and e.polarity == "negative"]
    assert matches
    item = next(e for e in matches if expected_text.lower() in e.statement.lower())
    assert narrative[item.start:item.end] == item.quote == item.statement


@pytest.mark.parametrize(
    ("narrative", "criterion", "aspect"),
    [
        ("Cycles are every 36 days.", "C1", "ovulation"),
        ("The mFG score is 8.", "C2", "clinical"),
        ("The mFG score is 6 using the clinic's threshold of 5.", "C2", "clinical"),
        ("Ultrasound shows 20 follicles in the right ovary.", "C3", "ultrasound"),
        ("The left ovarian volume is 10.0 mL.", "C3", "ultrasound"),
    ],
)
def test_threshold_positive_evidence(narrative, criterion, aspect):
    matches = [e for e in extract_evidence(narrative) if e.criterion == criterion]
    assert any(e.polarity == "positive" and e.aspect == aspect for e in matches)


def test_below_threshold_plural_ovarian_volume_is_negative():
    narrative = "Ultrasound shows 14 follicles per ovary and ovarian volumes of 7 mL."
    matches = [e for e in extract_evidence(narrative) if e.criterion == "C3"]
    assert matches
    assert {e.polarity for e in matches} == {"negative"}


def test_c2_requires_both_negative_pathways_to_be_unsupported(retriever, test_settings):
    clinical_only = run_assessment(
        "A 28-year-old has no hirsutism.", retriever, test_settings
    )
    assert clinical_only.assessments["C2"].status == CriterionStatus.INDETERMINATE

    both = run_assessment(
        "A 28-year-old has no hirsutism and normal LC-MS/MS total and free testosterone.",
        retriever, test_settings,
    )
    assert both.assessments["C2"].status == CriterionStatus.UNSUPPORTED


def test_c2_positive_or_pathway_wins_when_other_pathway_is_negative(retriever, test_settings):
    trace = run_assessment(
        "A 28-year-old has hirsutism and normal LC-MS/MS total and free testosterone.",
        retriever, test_settings,
    )
    assert trace.assessments["C2"].status == CriterionStatus.SUPPORTED


def test_gemma_negative_reversal_is_corrected_and_audited(retriever, test_settings, ollama):
    server = ollama(
        {"status": "supported", "rationale": "Incorrectly reversed negative evidence."},
        models=[{"name": "gemma3:4b", "digest": DIGEST}],
    )
    trace = run_assessment(
        "A 28-year-old has regular 28-day cycles, no clinical or biochemical "
        "hyperandrogenism, and normal ovarian morphology.",
        retriever,
        replace(test_settings, llm_base_url=server.url, llm_model="gemma3:4b"),
    )
    assert len(server.requests) == 3
    for body in server.requests:
        prompt = json.loads(body["messages"][0]["content"])
        assert "evidence_polarity_summary" in prompt
        assert "required_status_from_deterministic_polarity_policy" in prompt
    for criterion in ("C1", "C2", "C3"):
        assert trace.assessments[criterion].status == CriterionStatus.UNSUPPORTED
        execution = trace.model["criteria"][criterion]
        assert execution["mode"] == "ollama_corrected"
        assert execution["original_status"] == "supported"
        assert "violated deterministic polarity policy" in execution["correction_reason"]
        assert execution["evidence_polarity"]
    assert len(trace.corrections) == 3
    assert trace.validation_failures == []
    # Was "1.2"; the RAG upgrade bumped the audit-trace schema to 2.0 (see README).
    assert trace.schema_version == "2.0"
    assert all(result.passed for result in trace.validators)


def test_polarity_validator_rejects_negative_only_supported_assessment(retriever, test_settings):
    trace = run_assessment(
        "A 28-year-old has regular 28-day cycles.", retriever, test_settings
    )
    trace.assessments["C1"].status = CriterionStatus.SUPPORTED
    result = validate_polarity_consistency(trace)
    assert not result.passed
    assert "requiring unsupported" in result.errors[0]


def test_audit_trace_records_polarity_and_no_correction_for_deterministic_mode(retriever, test_settings):
    trace = run_assessment(
        "A 28-year-old has regular 28-day cycles.", retriever, test_settings
    )
    execution = trace.model["criteria"]["C1"]
    assert execution["evidence_polarity"] == {"ovulation": ["negative"]}
    assert execution["correction_reason"] is None
    validator = next(v for v in trace.validators if v.name == "polarity_consistency")
    assert validator.passed
