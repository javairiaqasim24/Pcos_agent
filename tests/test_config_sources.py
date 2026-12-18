from dataclasses import replace
from pathlib import Path

import pytest
from conftest import SMALL_CASE_PDF, copy_pdf, require

from pcos_agent.config import (
    ENCODER_NAME,
    ENCODER_REVISION,
    LLM_MODEL,
    PROJECT_ROOT,
    ChunkingConfig,
    EncoderConfig,
    assert_private_store_path,
    index_fingerprint,
)
from pcos_agent.sources import build_manifest, load_manifest, verify_source


def test_store_path_must_be_outside_repo_and_onedrive(tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        assert_private_store_path(PROJECT_ROOT / "chroma")
    monkeypatch.setenv("OneDrive", str(tmp_path / "OneDrive"))
    with pytest.raises(ValueError):
        assert_private_store_path(tmp_path / "OneDrive" / "store")
    assert assert_private_store_path(tmp_path / "local" / "store") == (tmp_path / "local" / "store").resolve()


def test_pinned_models():
    assert ENCODER_NAME == "BAAI/bge-large-en-v1.5"
    assert len(ENCODER_REVISION) == 40
    assert LLM_MODEL == "medgemma:27b-it-q4_K_M"


def test_fingerprint_changes_with_encoder_or_chunking():
    base = index_fingerprint(EncoderConfig(), ChunkingConfig())
    assert base == index_fingerprint(EncoderConfig(), ChunkingConfig())
    assert base != index_fingerprint(replace(EncoderConfig(), revision="other"), ChunkingConfig())
    assert base != index_fingerprint(EncoderConfig(), replace(ChunkingConfig(), max_tokens=256))
    assert base != index_fingerprint(replace(EncoderConfig(), query_instruction=""), ChunkingConfig())


def test_repository_manifest_records_sources():
    entries = load_manifest(PROJECT_ROOT / "sources" / "manifest.json")
    by_id = {e.document_id: e for e in entries}
    monash = by_id["monash-pcos-2023"]
    assert monash.split == "index" and monash.source_type == "guideline"
    assert "February 2023" in monash.version and "PMOS" in monash.version
    assert monash.doi == "10.26180/24003834.v1" and monash.pages == 274
    assert sum(e.path == "pcos-guideline-2023.pdf" for e in entries) == 1  # not duplicated
    for e in entries:
        assert len(e.sha256) == 64 and e.license_status and e.title and e.disease
        if e.source_type == "case_report":
            assert e.authority == "secondary_example" and e.pmcid
        else:
            assert e.authority == "authoritative" and e.doi
    heldout = [e for e in entries if e.split == "heldout_eval"]
    assert len(heldout) == 8 and all(e.source_type == "case_report" for e in heldout)


def _layout(tmp_path, csv_sha, distinct_heldout=True):
    data = tmp_path / "data"
    src = require(SMALL_CASE_PDF)
    copy_pdf(src, data / "pdfs of case reports" / "case_reports" / "hyperprolactinemia" / "PMC3562590.pdf")
    loose = copy_pdf(src, data / "pdfs of case reports" / "hyperprolactinemia_PMC9999999.pdf")
    if distinct_heldout:
        loose.write_bytes(loose.read_bytes() + b"\n%distinct\n")
    (data / "pdfs of case reports" / "case_reports" / "sources.csv").write_text(
        "group,pmcid,pmid,title,journal,year,doi,pages,license_code,pubmed_url,article_url,pdf_url,sha256\n"
        f"hyperprolactinemia,PMC3562590,1,T,J,2013,10.1/x,4,CC BY,,https://a,https://x/PMC3562590.1/PMC3562590.1.pdf,{csv_sha}\n",
        encoding="utf-8",
    )
    return data


def test_manifest_builder_hashes_splits_and_mismatch(tmp_path):
    from pcos_agent.sources import sha256_file

    real_sha = sha256_file(require(SMALL_CASE_PDF))
    data = _layout(tmp_path, real_sha)
    manifest = build_manifest(data)
    by_id = {e["document_id"]: e for e in manifest["entries"]}
    assert by_id["case-pmc3562590"]["split"] == "index"
    assert by_id["case-pmc3562590"]["license_status"] == "open_access_cc_by"
    assert by_id["case-pmc3562590"]["version"] == "PMC OA v1"
    heldout = by_id["heldout-pmc9999999"]
    assert heldout["split"] == "heldout_eval" and heldout["disease"] == "hyperprolactinemia"
    assert manifest["manifest_version"] == build_manifest(data)["manifest_version"]

    data2 = _layout(tmp_path / "b", "0" * 64)
    (data2 / "pdfs of case reports" / "hyperprolactinemia_PMC9999999.pdf").unlink()
    bad = {e["document_id"]: e for e in build_manifest(data2)["entries"]}
    assert bad["case-pmc3562590"]["split"] == "excluded"
    assert "differs" in bad["case-pmc3562590"]["notes"]


def test_duplicate_pdf_bytes_rejected(tmp_path):
    from pcos_agent.sources import sha256_file

    data = _layout(tmp_path, sha256_file(require(SMALL_CASE_PDF)), distinct_heldout=False)
    with pytest.raises(ValueError, match="Duplicate sha256"):
        build_manifest(data)  # the loose held-out copy has identical bytes to an indexed PDF


def test_verify_source_detects_modified_pdf(tmp_path):
    from pcos_agent.sources import SourceEntry, sha256_file

    pdf = copy_pdf(require(SMALL_CASE_PDF), tmp_path / "x.pdf")
    e = SourceEntry("d", "t", "case_report", "x", "p", 2020, "v", "x.pdf", sha256_file(pdf), "l")
    assert verify_source(e, tmp_path) == pdf
    pdf.write_bytes(pdf.read_bytes() + b"\n%tampered")
    with pytest.raises(ValueError, match="differs from manifest"):
        verify_source(e, tmp_path)
    assert Path(pdf).exists()
