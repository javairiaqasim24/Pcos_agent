"""Chroma persistence, cosine space, explicit embeddings only, fingerprint enforcement."""
import os

import pytest
from conftest import ENTRIES, SYNTHETIC, make_store, populate

from pcos_agent.config import PRIMARY_GUIDELINE_ID
from pcos_agent.vectorstore import IndexMismatchError


def test_persists_across_client_instances(tmp_path, stub_encoder):
    path = tmp_path / "chroma"
    store = populate(make_store(path, stub_encoder), stub_encoder)
    before = (store.count("guideline"), store.count("case_report"))
    del store
    reopened = make_store(path, stub_encoder)
    assert (reopened.count("guideline"), reopened.count("case_report")) == before == (6, 1)
    hit = reopened.query("guideline", stub_encoder.encode_queries(["irregular menstrual cycles"])[0], 1,
                         {"document_id": PRIMARY_GUIDELINE_ID})[0]
    assert "Irregular menstrual cycles" in hit.text and hit.metadata["pages"] == "59"


def test_cosine_space_and_encoder_recorded(synthetic_store):
    meta = synthetic_store.collection("guideline").metadata
    assert meta["hnsw:space"] == "cosine"
    assert meta["encoder_name"] == "test/stub-encoder" and meta["index_fingerprint"] == synthetic_store.fingerprint


def test_cosine_distance_for_identical_normalised_vector(synthetic_store, stub_encoder):
    text = SYNTHETIC[0][1]
    vector = stub_encoder.encode_passages([f"{SYNTHETIC[0][3]}\n{text}"])[0]
    hit = synthetic_store.query("guideline", vector, 1, None)[0]
    assert hit.text == text and hit.distance == pytest.approx(0.0, abs=1e-5)


def test_no_default_embedding_function(synthetic_store):
    collection = synthetic_store.collection("guideline")
    with pytest.raises(Exception):
        collection.add(ids=["x"], documents=["text without a vector"])
    with pytest.raises(Exception):
        collection.query(query_texts=["text query"], n_results=1)


def test_fingerprint_mismatch_refused_then_rebuilt(tmp_path, stub_encoder):
    path = tmp_path / "chroma"
    populate(make_store(path, stub_encoder, fingerprint="aaaa"), stub_encoder)
    other = make_store(path, stub_encoder, fingerprint="bbbb")
    with pytest.raises(IndexMismatchError):
        other.count("guideline")
    assert other.stored_fingerprints()["guidelines"] == "aaaa"
    dropped = other.ensure_collections()
    assert set(dropped) == {"guidelines", "case_reports"}
    assert other.count("guideline") == 0


def test_replace_document_is_idempotent(tmp_path, stub_encoder):
    store = populate(make_store(tmp_path / "c", stub_encoder), stub_encoder)
    ids_before = sorted(h.chunk_id for h in store.all_chunks("guideline"))
    populate(store, stub_encoder)
    assert sorted(h.chunk_id for h in store.all_chunks("guideline")) == ids_before
    # Replacing a document with fewer chunks removes the stale ones.
    shorter = [c for c in SYNTHETIC if c[0] != PRIMARY_GUIDELINE_ID] + [SYNTHETIC[0]]
    populate(store, stub_encoder, chunks=shorter, entries=ENTRIES)
    assert len([h for h in store.all_chunks("guideline") if h.metadata["document_id"] == PRIMARY_GUIDELINE_ID]) == 1


def test_none_metadata_is_dropped_and_non_scalars_rejected(tmp_path, stub_encoder):
    # Regression: 8 case reports have no journal/year in sources.csv; year=None crashed Chroma.
    from pcos_agent.vectorstore import sanitize_metadata

    assert sanitize_metadata({"year": None, "doi": "x", "page_start": 3, "has_table": False}, "d") == {
        "doi": "x", "page_start": 3, "has_table": False}
    with pytest.raises(TypeError, match="unsupported type list"):
        sanitize_metadata({"pages": [1, 2]}, "d")
    store = make_store(tmp_path / "c", stub_encoder)
    store.ensure_collections()
    store.replace_document("case_report", "doc", ["doc:0000:a"], ["text"],
                           [{"document_id": "doc", "source_sha256": "s", "year": None}],
                           stub_encoder.encode_passages(["text"]))
    assert "year" not in store.all_chunks("case_report")[0].metadata


# -- Chroma HNSW cache capacity (see ensure_chroma_cache_capacity in vectorstore.py) -------

def test_chroma_hnsw_cache_is_large_enough_for_two_collection_stores(tmp_path, stub_encoder):
    """Chroma derives the cache size from the msvcrt stdio limit that VectorStore raises."""
    store = make_store(tmp_path / "chroma", stub_encoder)
    assert store._client._server.hnsw_cache_size >= 400


@pytest.mark.skipif(os.name != "nt", reason="Windows C-runtime stream limits")
def test_open_file_streams_cover_a_full_chroma_cache(tmp_path, stub_encoder):
    """Chroma's '// 5' sizing assumes the files a full cache keeps open fit in the stream
    limit. The files are opened through ucrt, so its limit must cover 5 x the cache size;
    otherwise a full cache starves every other file open in the process."""
    import ctypes

    store = make_store(tmp_path / "chroma", stub_encoder)
    assert ctypes.cdll.ucrtbase._getmaxstdio() >= 5 * store._client._server.hnsw_cache_size


@pytest.mark.slow
def test_fresh_two_collection_stores_stay_readable(tmp_path, stub_encoder):
    """Regression for 'Error creating hnsw segment reader: Nothing found on disk'.

    With Chroma's default Windows cache (102 indexes) about 2% of fresh stores lost their
    guideline index when the case-report collection was written; 300 stores then fail
    with probability above 99%.
    """
    failures = []
    for i in range(300):
        store = populate(make_store(tmp_path / f"s{i}", stub_encoder), stub_encoder)
        try:
            for source_type in ("guideline", "case_report"):
                store.collection(source_type).get(include=["embeddings"])
        except Exception as exc:  # noqa: BLE001 - record and report every failing store
            failures.append((i, str(exc)[:100]))
    assert failures == []
