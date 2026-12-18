"""End-to-end agent behaviour, ported from the keyword GuidelineStore to the retrieval pipeline.

`run_assessment` runs against the Chroma-backed Retriever over the isolated synthetic test
index (conftest `retriever` fixture, a fresh tmp_path store per test). Ollama is either a
real-HTTP fake (conftest `ollama`) or an unreachable transport, as in the original tests.
"""
from dataclasses import replace

import pytest
from conftest import DIGEST

from pcos_agent.config import Settings
from pcos_agent.pipeline import run_assessment


def test_independent_criteria_and_missing_is_indeterminate(retriever, test_settings):
    trace = run_assessment(
        "A 28-year-old has irregular menstrual cycles. There is no clinical or biochemical hyperandrogenism. No imaging is available.",
        retriever, test_settings,
    )
    assert trace.assessments["C1"].status == "supported"
    assert trace.assessments["C2"].status == "unsupported"
    assert trace.assessments["C3"].status == "indeterminate"
    assert all(result.passed for result in trace.validators)


def test_conflict_is_indeterminate(retriever, test_settings):
    trace = run_assessment(
        "She reports regular periods but elsewhere reports irregular periods.", retriever, test_settings
    )
    assert trace.assessments["C1"].status == "indeterminate"


def test_page_level_retrieval(retriever):
    # Was: the keyword store returned the ultrasound/AMH page (24). The synthetic index
    # holds the ultrasound/AMH rule on page 66; retrieval must return that chunk, with its
    # page and a verbatim quote.
    hits = retriever.search("guideline", ["AMH ultrasound adolescents"], 1, None)
    assert hits[0].page == 66
    assert hits[0].quote


@pytest.mark.parametrize("tag", ["gemma3:1b", "gemma3:4b", "gemma3:12b", "gemma3:27b"])
def test_gemma_variant_selected_from_environment(monkeypatch, tag):
    monkeypatch.setenv("PCOS_LLM_MODEL", tag)
    assert Settings.from_env().llm_model == tag


def test_ollama_is_used_and_audited(retriever, test_settings, ollama):
    server = ollama(
        {"status": "supported", "rationale": "Grounded in the supplied evidence."},
        models=[{"name": "gemma3:12b", "digest": DIGEST}],
    )
    settings = replace(test_settings, llm_base_url=server.url, llm_model="gemma3:12b")
    trace = run_assessment("A 28-year-old has irregular menstrual cycles and hirsutism.", retriever, settings)

    chat_paths = [path for method, path in server.paths if method == "POST"]
    assert chat_paths and set(chat_paths) == {"/api/chat"}
    body = server.requests[0]
    assert body["model"] == "gemma3:12b"
    assert body["format"]["properties"]["status"]["enum"] == [
        "supported", "unsupported", "indeterminate"
    ]
    assert trace.model["criteria"]["C1"]["mode"] == "ollama"
    assert trace.model["criteria"]["C1"]["model"] == "gemma3:12b"


def test_ollama_failure_is_explicitly_audited(retriever, test_settings, monkeypatch):
    def fail(*_args, **_kwargs):
        raise OSError("Ollama is offline")

    monkeypatch.setattr("urllib.request.urlopen", fail)
    settings = replace(test_settings, llm_base_url="http://127.0.0.1:11434", llm_model="gemma3:1b")
    trace = run_assessment("A 28-year-old has irregular menstrual cycles.", retriever, settings)
    execution = trace.model["criteria"]["C1"]
    assert execution["mode"] == "deterministic_fallback"
    assert "Ollama is offline" in execution["fallback_reason"]
