"""Docling extraction, page provenance, stable IDs and idempotent ingestion (real models)."""
from dataclasses import replace
from types import SimpleNamespace

import pytest
from conftest import SMALL_CASE_PDF, copy_pdf, require

from pcos_agent.ingest import chunk_document, stable_chunk_id
from pcos_agent.sources import SourceEntry, sha256_file


def test_stable_chunk_id_is_deterministic():
    a = stable_chunk_id("doc", 3, "Some text")
    assert a == stable_chunk_id("doc", 3, "Some text")
    assert a != stable_chunk_id("doc", 3, "Some text!") != stable_chunk_id("doc", 4, "Some text")
    assert a.startswith("doc:0003:")


class _FakeChunker:
    """Mimics HybridChunker output to test provenance handling without loading models."""

    def __init__(self, chunks):
        self._chunks = chunks

    def chunk(self, dl_doc):
        return iter(self._chunks)

    def contextualize(self, chunk):
        return " > ".join(chunk.meta.headings) + "\n" + chunk.text


def _raw(text, pages, label="text", headings=("Heading",)):
    items = [SimpleNamespace(label=label, prov=[SimpleNamespace(page_no=p) for p in pages])]
    return SimpleNamespace(text=text, meta=SimpleNamespace(doc_items=items, headings=list(headings)))


def test_chunks_without_page_provenance_are_flagged_not_indexed():
    chunker = _FakeChunker([_raw("Cited text.", [4, 5]), _raw("Orphan text.", []), _raw("  ", [1])])
    citable, missing = chunk_document(None, "doc", chunker)
    assert [c.text for c in citable] == ["Cited text."]
    assert citable[0].pages == [4, 5] and citable[0].embed_text.startswith("Heading\n")
    assert len(missing) == 1 and missing[0]["text"] == "Orphan text."


@pytest.fixture(scope="module")
def bge():
    from pcos_agent.config import EncoderConfig
    from pcos_agent.embeddings import BGEEncoder

    try:
        return BGEEncoder(EncoderConfig())
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"bge-large not available: {exc}")


@pytest.mark.slow
def test_docling_ingestion_end_to_end(tmp_path, bge):
    from pcos_agent.config import Settings
    from pcos_agent.ingest import ingest
    from pcos_agent.vectorstore import VectorStore

    data = tmp_path / "data"
    pdf = copy_pdf(require(SMALL_CASE_PDF), data / "case.pdf")
    original_bytes = pdf.read_bytes()
    from pypdf import PdfReader

    n_pages = len(PdfReader(pdf).pages)
    e = SourceEntry("case-test", "Test case", "case_report", "hyperprolactinemia", "J", 2013, "PMC OA v1",
                    "case.pdf", sha256_file(pdf), "open_access_cc_by", authority="secondary_example", pages=n_pages)
    settings = replace(Settings(), data_dir=data, store_dir=tmp_path / "chroma", cache_dir=tmp_path / "cache")
    store = VectorStore(settings.store_dir, settings.fingerprint, bge.describe())
    md = tmp_path / "md"

    first = ingest([e], settings, store, bge, markdown_dir=md, progress=lambda *_: None)
    doc = first["documents"][0]
    assert doc["status"] == "indexed", doc
    assert doc["conversion_status"] == "success"
    assert doc["chunks_indexed"] > 0 and doc["chunks_missing_provenance"] == []
    assert doc["qc"]["status"] in {"pass", "warn"}
    assert doc["qc"]["units"]["counts"]["not_found"] <= max(1, sum(doc["qc"]["units"]["counts"].values()) // 10)
    assert (md / "case-test.md").read_text(encoding="utf-8").strip()  # optional review export

    chunks = store.all_chunks("case_report")
    assert len(chunks) == doc["chunks_indexed"]
    for hit in chunks:
        pages = [int(p) for p in hit.metadata["pages"].split(",")]
        assert pages and all(1 <= p <= n_pages for p in pages)
        assert hit.metadata["source_sha256"] == e.sha256 and hit.metadata["index_fingerprint"] == settings.fingerprint
        assert hit.metadata["authority"] == "secondary_example"
    assert any(hit.metadata["heading"] for hit in chunks)  # structure-aware headings preserved
    ids = sorted(h.chunk_id for h in chunks)

    # Idempotent: unchanged source is skipped; forced re-ingestion reproduces identical IDs.
    second = ingest([e], settings, store, bge, progress=lambda *_: None)
    assert second["documents"][0]["status"] == "unchanged"
    third = ingest([e], settings, store, bge, force=True, progress=lambda *_: None)
    assert third["documents"][0]["status"] == "indexed"
    assert sorted(h.chunk_id for h in store.all_chunks("case_report")) == ids
    assert pdf.read_bytes() == original_bytes  # source PDF unchanged

    # A modified PDF is refused rather than indexed.
    pdf.write_bytes(original_bytes + b"\n%changed\n")
    fourth = ingest([e], settings, store, bge, force=True, progress=lambda *_: None)
    assert fourth["documents"][0]["status"] == "failed"


@pytest.mark.slow
def test_bge_encoder_consistency(bge):
    from pcos_agent.config import BGE_QUERY_INSTRUCTION, ENCODER_REVISION

    info = bge.describe()
    assert info["name"] == "BAAI/bge-large-en-v1.5" and info["revision"] == ENCODER_REVISION
    assert info["dimension"] == 1024
    q = "irregular menstrual cycles definition"
    vq = bge.encode_queries([q])[0]
    assert sum(v * v for v in vq) == pytest.approx(1.0, abs=1e-4)
    assert vq == pytest.approx(bge.encode_passages([BGE_QUERY_INSTRUCTION + q])[0], abs=1e-5)
    assert vq != pytest.approx(bge.encode_passages([q])[0], abs=1e-3)
    assert bge.encode_queries([q])[0] == pytest.approx(vq, abs=1e-6)  # deterministic
    relevant, unrelated = bge.encode_passages([
        "Irregular menstrual cycles are defined as < 21 or > 35 days.",
        "Levothyroxine dosing in elderly patients with heart disease.",
    ])
    dot = lambda a, b: sum(x * y for x, y in zip(a, b))
    assert dot(vq, relevant) > dot(vq, unrelated)


def test_qc_units_ignore_urls_and_flag_page_mismatch():
    from pcos_agent.ingest import Chunk
    from pcos_agent.qc import check_units, squash

    chunk = Chunk("d:0000:x", "d", 0, "Cycles > 35 days. See https://doi.org/10.1/a%2824%29 and x%2824%.",
                  "", [], [2], ["text"], False)
    pages = {1: squash("other"), 2: squash("cycles > 35 days")}
    result = check_units([chunk], pages)
    assert result["counts"] == {"verified": 1, "adjacent_page": 0, "not_found": 0}
    moved = Chunk("d:0001:y", "d", 1, "Volume 10 ml.", "", [], [1], ["text"], False)
    assert check_units([moved], {1: squash("nothing"), 2: squash("volume 10 ml")})["counts"]["adjacent_page"] == 1
