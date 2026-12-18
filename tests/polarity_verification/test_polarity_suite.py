"""Polarity verification through the full pipeline, ported to the retrieval pipeline.

Originally written against the page-level keyword GuidelineStore (removed in the RAG
upgrade). Every check now runs `run_assessment` with the Chroma-backed Retriever over
the synthetic test index (conftest `retriever` fixture), and the adversarial checks go
through a real HTTP fake of Ollama, so the model/digest check runs as in production.
The expected statuses are unchanged: retrieval supplies citations only and must never
alter criterion polarity.
"""
from __future__ import annotations

import json
from dataclasses import replace

import pytest

from pcos_agent.config import LLM_MODEL, LLM_MODEL_DIGEST_PREFIX, PROJECT_ROOT
from pcos_agent.models import CriterionStatus
from pcos_agent.pipeline import run_assessment
from pcos_agent.reasoning import Reasoner
from pcos_agent.validators import validate_polarity_consistency

DATASET = PROJECT_ROOT / "synthetic_evaluation_dataset"


STATE_CASES = [
    pytest.param("C1", "A 28-year-old has cycles every 50 days.", "supported", id="C1-positive-only-supported"),
    pytest.param("C1", "A 28-year-old has regular 28-day cycles.", "unsupported", id="C1-negative-only-unsupported"),
    pytest.param("C1", "A 28-year-old presents for counseling.", "indeterminate", id="C1-no-evidence-indeterminate"),
    pytest.param("C1", "A 28-year-old reports regular cycles and irregular cycles.", "indeterminate", id="C1-conflict-indeterminate"),
    pytest.param("C1", "A 28-year-old reports monthly periods.", "indeterminate", id="C1-inadequate-indeterminate"),
    pytest.param("C2", "A 28-year-old has hirsutism.", "supported", id="C2-clinical-positive-supported"),
    pytest.param("C2", "A 28-year-old has elevated free testosterone.", "supported", id="C2-biochemical-positive-supported"),
    pytest.param("C2", "A 28-year-old has no clinical or biochemical hyperandrogenism.", "unsupported", id="C2-both-pathways-negative-unsupported"),
    pytest.param("C2", "A 28-year-old presents for counseling.", "indeterminate", id="C2-no-evidence-indeterminate"),
    pytest.param("C2", "A 28-year-old reports hirsutism and no hirsutism.", "indeterminate", id="C2-conflict-indeterminate"),
    pytest.param("C2", "A 28-year-old has an mFG score of 4.", "indeterminate", id="C2-inadequate-mfg-indeterminate"),
    pytest.param("C2", "A 28-year-old has hirsutism and normal LC-MS/MS total and free testosterone.", "supported", id="C2-clinical-positive-biochemical-negative-supported"),
    pytest.param("C2", "A 28-year-old has no hirsutism and elevated free testosterone.", "supported", id="C2-clinical-negative-biochemical-positive-supported"),
    pytest.param("C2", "A 28-year-old has no hirsutism.", "indeterminate", id="C2-one-negative-pathway-indeterminate"),
    pytest.param("C3", "A 28-year-old has 22 follicles in one ovary.", "supported", id="C3-positive-only-supported"),
    pytest.param("C3", "A 28-year-old has normal ovarian morphology.", "unsupported", id="C3-negative-only-unsupported"),
    pytest.param("C3", "A 28-year-old presents for counseling.", "indeterminate", id="C3-no-evidence-indeterminate"),
    pytest.param("C3", "A 28-year-old has normal ovarian morphology and 22 follicles in one ovary.", "indeterminate", id="C3-conflict-indeterminate"),
    pytest.param("C3", "A 28-year-old has high AMH.", "indeterminate", id="C3-inadequate-amh-indeterminate"),
]


@pytest.mark.parametrize("criterion,narrative,expected", STATE_CASES)
def test_complete_pipeline_polarity_matrix(retriever, test_settings, criterion, narrative, expected):
    trace = run_assessment(narrative, retriever, test_settings)
    assert trace.assessments[criterion].status.value == expected
    polarity = next(v for v in trace.validators if v.name == "polarity_consistency")
    assert polarity.passed, polarity.errors
    assert trace.validation_failures == []


ADVERSARIAL_CASES = [
    pytest.param("C1", "A 28-year-old has regular 28-day cycles.", "supported", "unsupported", id="negative-as-supported-C1"),
    pytest.param("C2", "A 28-year-old has no clinical or biochemical hyperandrogenism.", "supported", "unsupported", id="negative-as-supported-C2"),
    pytest.param("C3", "A 28-year-old has normal ovarian morphology.", "supported", "unsupported", id="negative-as-supported-C3"),
    pytest.param("C1", "A 28-year-old has cycles every 50 days.", "unsupported", "supported", id="positive-as-unsupported-C1"),
    pytest.param("C2", "A 28-year-old has hirsutism.", "unsupported", "supported", id="positive-as-unsupported-C2"),
    pytest.param("C3", "A 28-year-old has 22 follicles in one ovary.", "unsupported", "supported", id="positive-as-unsupported-C3"),
    pytest.param("C1", "A 28-year-old has regular cycles and irregular cycles.", "supported", "indeterminate", id="conflict-as-supported-C1"),
    pytest.param("C2", "A 28-year-old has hirsutism and no hirsutism.", "supported", "indeterminate", id="conflict-as-supported-C2"),
    pytest.param("C3", "A 28-year-old has normal ovarian morphology and 22 follicles in one ovary.", "supported", "indeterminate", id="conflict-as-supported-C3"),
    pytest.param("C2", "A 28-year-old has hirsutism and normal LC-MS/MS total and free testosterone.", "unsupported", "supported", id="C2-positive-OR-pathway-as-unsupported"),
]


@pytest.mark.parametrize("criterion,narrative,adversarial,expected", ADVERSARIAL_CASES)
def test_adversarial_llm_is_corrected_and_audited(retriever, test_settings, ollama,
                                                  criterion, narrative, adversarial, expected):
    server = ollama({"status": adversarial, "rationale": f"Adversarial response: {adversarial}"})
    settings = replace(test_settings, llm_base_url=server.url)
    reasoner = Reasoner(server.url, LLM_MODEL, timeout=10, digest_prefix=LLM_MODEL_DIGEST_PREFIX)
    trace = run_assessment(narrative, retriever, settings, reasoner)

    assert trace.assessments[criterion].status.value == expected
    execution = trace.model["criteria"][criterion]
    assert execution["mode"] == "ollama_corrected"
    assert execution["original_status"] == adversarial
    assert execution["correction_reason"]
    correction = next(item for item in trace.corrections if item["criterion"] == criterion)
    assert correction["corrected_status"] == expected
    assert all(v.passed for v in trace.validators), trace.validation_failures


@pytest.mark.parametrize("criterion,narrative,invalid", [
    pytest.param("C1", "A 28-year-old has regular 28-day cycles.", CriterionStatus.SUPPORTED, id="validator-rejects-C1-negative-as-supported"),
    pytest.param("C2", "A 28-year-old has hirsutism.", CriterionStatus.UNSUPPORTED, id="validator-rejects-C2-positive-as-unsupported"),
    pytest.param("C3", "A 28-year-old has normal ovarian morphology and 22 follicles in one ovary.", CriterionStatus.SUPPORTED, id="validator-rejects-C3-conflict-as-supported"),
])
def test_validator_rejects_post_pipeline_tampering(retriever, test_settings, criterion, narrative, invalid):
    trace = run_assessment(narrative, retriever, test_settings)
    trace.assessments[criterion].status = invalid
    result = validate_polarity_consistency(trace)
    assert not result.passed
    assert criterion in result.errors[0]


# Baseline cases with adequate textual negative evidence whose stored prediction from
# the first baseline was supported or indeterminate. The dataset files are read as test
# inputs only; no gold or prediction file is written.
BASELINE_REGRESSIONS = {
    "C1": [
        "PCOS-SYN-003", "PCOS-SYN-005", "PCOS-SYN-007", "PCOS-SYN-008",
        "PCOS-SYN-010", "PCOS-SYN-016", "PCOS-SYN-021", "PCOS-SYN-024",
        "PCOS-SYN-025", "PCOS-SYN-026", "PCOS-SYN-027", "PCOS-SYN-028",
        "PCOS-SYN-029", "PCOS-SYN-054", "PCOS-SYN-055", "PCOS-SYN-057",
    ],
    "C2": [
        "PCOS-SYN-002", "PCOS-SYN-005", "PCOS-SYN-006", "PCOS-SYN-008", "PCOS-SYN-021", "PCOS-SYN-022",
        "PCOS-SYN-023", "PCOS-SYN-025", "PCOS-SYN-027", "PCOS-SYN-028",
        "PCOS-SYN-053", "PCOS-SYN-055", "PCOS-SYN-056",
    ],
    "C3": [
        "PCOS-SYN-005", "PCOS-SYN-006", "PCOS-SYN-007", "PCOS-SYN-009",
        "PCOS-SYN-021", "PCOS-SYN-022", "PCOS-SYN-023", "PCOS-SYN-025",
        "PCOS-SYN-027",
    ],
}


@pytest.mark.parametrize(
    "criterion,case_id",
    [pytest.param(criterion, case_id, id=f"baseline-{criterion}-{case_id}")
     for criterion, case_ids in BASELINE_REGRESSIONS.items() for case_id in case_ids],
)
def test_targeted_old_unsupported_failures_now_reach_unsupported(retriever, test_settings, criterion, case_id):
    narrative_path = DATASET / "model_inputs" / f"{case_id}.txt"
    gold_path = DATASET / "ground_truth" / f"{case_id}.json"
    if not (narrative_path.exists() and gold_path.exists()):
        pytest.skip(f"{case_id} not available in {DATASET}")
    narrative = narrative_path.read_text(encoding="utf-8").strip()
    gold = json.loads(gold_path.read_text(encoding="utf-8"))
    assert gold["labels"][criterion] == "unsupported"
    trace = run_assessment(narrative, retriever, test_settings)
    assert trace.assessments[criterion].status == CriterionStatus.UNSUPPORTED
    assert next(v for v in trace.validators if v.name == "polarity_consistency").passed


def test_unsupported_is_reachable_in_final_serialized_trace(retriever, test_settings):
    trace = run_assessment(
        "A 28-year-old has regular 28-day cycles, no clinical or biochemical "
        "hyperandrogenism, and normal ovarian morphology.",
        retriever,
        test_settings,
    )
    payload = trace.to_dict()
    assert {payload["assessments"][criterion]["status"] for criterion in ("C1", "C2", "C3")} == {"unsupported"}
    assert payload["overall_assessment"]["status"] == "pcos_criteria_not_met"
