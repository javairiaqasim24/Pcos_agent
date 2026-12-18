"""MedGemma via Ollama: pinned tag/digest, structured JSON, polarity and grounding guards."""
import json

import pytest

from pcos_agent.config import LLM_MODEL, LLM_MODEL_DIGEST_PREFIX
from pcos_agent.extraction import extract_evidence
from pcos_agent.models import CriterionStatus
from pcos_agent.reasoning import Reasoner

DIGEST = LLM_MODEL_DIGEST_PREFIX + "0" * 52  # the digest the conftest fake Ollama reports

EVIDENCE = [e for e in extract_evidence("Irregular cycles every 40 days.") if e.criterion == "C1"]
CONTEXT = "[monash-pcos-2023 p.59] Irregular cycles are < 21 or > 35 days."


def reasoner(url):
    return Reasoner(url, LLM_MODEL, timeout=10, digest_prefix=LLM_MODEL_DIGEST_PREFIX)


def test_structured_request_and_accepted_rationale(ollama):
    server = ollama({"status": "supported", "rationale": "Cycles every 40 days exceed 35 days [monash-pcos-2023 p.59]."})
    r = reasoner(server.url)
    finding = r.assess("C1", EVIDENCE, CONTEXT)
    assert finding.execution_mode == "ollama" and finding.status == CriterionStatus.SUPPORTED
    assert r.model_digest == DIGEST
    body = server.requests[0]
    assert body["model"] == "medgemma:27b-it-q4_K_M"
    assert body["format"]["required"] == ["status", "rationale"]
    assert body["options"]["temperature"] == 0 and body["options"]["num_ctx"] >= 8192
    prompt = json.loads(body["messages"][0]["content"])
    assert prompt["required_status_from_deterministic_polarity_policy"] == "supported"
    assert any("Never infer" in rule for rule in prompt["rules"])


def test_status_reversal_is_corrected(ollama):
    server = ollama({"status": "unsupported", "rationale": "Cycles are fine."})
    finding = reasoner(server.url).assess("C1", EVIDENCE, CONTEXT)
    assert finding.status == CriterionStatus.SUPPORTED and finding.execution_mode == "ollama_corrected"
    assert finding.original_status == CriterionStatus.UNSUPPORTED


def test_ungrounded_number_in_rationale_is_replaced(ollama):
    server = ollama({"status": "supported", "rationale": "Testosterone of 3.4 nmol/L also supports this."})
    finding = reasoner(server.url).assess("C1", EVIDENCE, CONTEXT)
    assert finding.execution_mode == "ollama_corrected" and "3.4" in finding.correction_reason
    assert "3.4" not in finding.rationale


@pytest.mark.parametrize("models, reason", [
    ([{"name": LLM_MODEL, "digest": "ffffffffffff" + "0" * 52}], "does not match pinned"),
    ([{"name": "gemma3:4b", "digest": DIGEST}], "is not installed"),
])
def test_wrong_or_missing_model_falls_back(ollama, models, reason):
    server = ollama({"status": "supported", "rationale": "x"}, models=models)
    finding = reasoner(server.url).assess("C1", EVIDENCE, CONTEXT)
    assert finding.execution_mode == "deterministic_fallback" and reason in finding.fallback_reason
    assert finding.status == CriterionStatus.SUPPORTED
    assert server.requests == []  # no chat request to an unverified model


def test_unreachable_server_falls_back():
    finding = Reasoner("http://127.0.0.1:9", LLM_MODEL, timeout=2, digest_prefix="x").assess("C1", EVIDENCE, CONTEXT)
    assert finding.execution_mode == "deterministic_fallback"


def test_case_reports_are_not_sent_to_the_llm(ollama, retriever, test_settings):
    from dataclasses import replace

    from pcos_agent.pipeline import run_assessment

    server = ollama({"status": "indeterminate", "rationale": "Evidence is missing."})
    settings = replace(test_settings, llm_base_url=server.url)
    run_assessment("Irregular cycles. TSH not measured.", retriever, settings, reasoner(server.url))
    sent = " ".join(r["messages"][0]["content"] for r in server.requests)
    assert "case-thyroid" not in sent and "Case:" not in sent
