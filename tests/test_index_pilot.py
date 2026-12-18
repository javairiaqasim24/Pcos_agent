"""Retrieval pilot against the real ingested index (skipped when it has not been built)."""
import pytest
from conftest import real_store_settings

from pcos_agent.config import PRIMARY_GUIDELINE_ID
from pcos_agent.sources import load_manifest

pytestmark = [pytest.mark.index, pytest.mark.slow]

# PDF pages known (from the QC critical-fact check) to state each diagnostic rule.
EXPECTED_PAGES = {"C1": {27, 59, 238}, "C2": {28, 29, 60, 61, 62, 63, 239}, "C3": {30, 31, 32, 66, 67, 68, 69, 239}}


@pytest.fixture(scope="module")
def runtime():
    settings = real_store_settings()
    if settings is None:
        pytest.skip("real index not built; run pcos-agent ingest")
    from pcos_agent.embeddings import BGEEncoder
    from pcos_agent.retrieval import Retriever
    from pcos_agent.vectorstore import VectorStore

    encoder = BGEEncoder(settings.encoder)
    store = VectorStore(settings.store_dir, settings.fingerprint, encoder.describe())
    entries = load_manifest(settings.manifest_path)
    return settings, Retriever(store, encoder, entries, settings), entries


def test_index_matches_manifest(runtime):
    settings, retriever, entries = runtime
    indexed = {h.metadata["document_id"] for st in ("guideline", "case_report") for h in retriever.store.all_chunks(st)}
    expected = {e.document_id for e in entries if e.split == "index"}
    assert indexed == expected
    assert retriever.store.stored_fingerprints() == {"guidelines": settings.fingerprint, "case_reports": settings.fingerprint}


@pytest.mark.parametrize("criterion", ["C1", "C2", "C3"])
def test_criterion_retrieval_hits_rule_pages(runtime, criterion):
    _, retriever, _ = runtime
    citations = retriever.criterion_citations(criterion)
    assert {c.document_id for c in citations} == {PRIMARY_GUIDELINE_ID}
    assert any(set(c.pages) & EXPECTED_PAGES[criterion] for c in citations), [(c.pages, c.heading) for c in citations]
    for c in citations:
        assert retriever.verify("pilot", c)["ok"]


def test_exclusion_routing_real(runtime):
    _, retriever, _ = runtime
    exclusions = {"routine_tests": {"prolactin": {"state": "abnormal"}}, "red_flags": [{"kind": "cushing_feature_cluster"}]}
    guidance = retriever.exclusion_guidance(exclusions)
    assert {c.disease for c in guidance["hyperprolactinemia"]["guideline_citations"]} == {"hyperprolactinemia"}
    assert {c.disease for c in guidance["cushing_syndrome"]["guideline_citations"]} == {"cushing_syndrome"}
    assert all(c.source_type == "case_report" for c in guidance["cushing_syndrome"]["case_report_examples"])


def test_no_leakage_in_real_index(runtime):
    from pcos_agent.leakage import check_leakage

    settings, retriever, entries = runtime
    report = check_leakage(retriever.store, entries, settings.data_dir)
    assert report["ok"], report["findings"]
