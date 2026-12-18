"""Persistent local Chroma store with separate guideline and case-report collections."""
from __future__ import annotations

import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import CASE_REPORT_COLLECTION, GUIDELINE_COLLECTION, assert_private_store_path

COLLECTIONS = {"guideline": GUIDELINE_COLLECTION, "case_report": CASE_REPORT_COLLECTION}

# Chroma 1.5.x sizes its in-process HNSW index cache from the C runtime's stdio limit
# (chromadb/api/rust.py: _getmaxstdio() // 5). On Windows that limit is 512, so the cache
# holds 102 indexes. Even with only two collections in a fresh database, writing the second
# sometimes evicts the first (about 2% of databases, fixed per database, independent of
# timing and of other open clients) - consistent with a sharded cache whose per-shard
# capacity is about one index at this size (inferred, not read from Chroma's source).
# A small collection that has not reached hnsw:sync_threshold has never been written to
# disk, so the evicted index cannot be reloaded: every later read of it fails with
# "Error creating hnsw segment reader: Nothing found on disk". Raising the limit before
# the client is created gives Chroma a 409-index cache (measured: 11/600 failed
# databases at 102, 0/2000 at 409). Large, already-persisted indexes reload from disk
# either way; this protects small or freshly written ones.
#
# Two runtimes are involved, and both must be raised:
# - msvcrt.dll is what Chroma *reads* to size the cache (max settable: 2048 -> 409 indexes).
# - ucrtbase.dll is what actually *opens* the files: Chroma's HNSW segments (4 open files
#   per cached index), Docling's parser resources, and other C extensions all share its
#   stream table (default 512). Chroma's "// 5" assumes the files it caches fit within
#   the limit it read, so raising only msvcrt lets a full cache (~1,640 files) exhaust
#   ucrt's 512 streams, after which unrelated opens fail ("Error loading hnsw index",
#   docling_parse "filename does not exists"). Measured: open HNSW files plateaued at
#   509 with ~64 live stores when only msvcrt was raised.
CHROMA_SIZING_STDIO_LIMIT = 2048  # msvcrt maximum; Chroma's cache = this // 5 = 409
UCRT_STDIO_LIMIT = 8192  # ucrt maximum; leaves headroom above 409 indexes x 4 files


def ensure_chroma_cache_capacity() -> None:
    """Raise the Windows C-runtime stdio limits so Chroma's HNSW cache is large and safe.

    Raises the ucrt stream limit (the files actually opened) before the msvcrt limit
    (what Chroma reads to size its cache), so the cache never outgrows the streams
    available. Must run before the first Chroma client is created in the process: Chroma
    reads the limit once, when it builds its shared system for a path. No-op elsewhere.
    """
    if os.name != "nt":
        return
    import ctypes

    ucrt = ctypes.cdll.ucrtbase
    if ucrt._getmaxstdio() < UCRT_STDIO_LIMIT:
        ucrt._setmaxstdio(UCRT_STDIO_LIMIT)
    if ucrt._getmaxstdio() < CHROMA_SIZING_STDIO_LIMIT:
        return  # cannot back a larger cache with real streams; keep Chroma's default sizing
    msvcrt = ctypes.windll.msvcrt
    if msvcrt._getmaxstdio() < CHROMA_SIZING_STDIO_LIMIT:
        msvcrt._setmaxstdio(CHROMA_SIZING_STDIO_LIMIT)


def sanitize_metadata(metadata: dict[str, Any], document_id: str) -> dict[str, Any]:
    """Chroma accepts only str/int/float/bool values: drop None, reject anything else."""
    clean: dict[str, Any] = {}
    for key, value in metadata.items():
        if value is None:
            continue
        if not isinstance(value, (str, int, float, bool)):
            raise TypeError(f"{document_id}: metadata {key!r} has unsupported type {type(value).__name__}")
        clean[key] = value
    return clean


class IndexMismatchError(RuntimeError):
    """The persisted index was built with a different encoder or chunking configuration."""


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    text: str
    metadata: dict[str, Any]
    distance: float

    @property
    def similarity(self) -> float:
        return 1.0 - self.distance


class VectorStore:
    def __init__(self, path: Path, fingerprint: str, encoder_info: dict[str, Any],
                 *, allow_any_path: bool = False) -> None:
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        self.path = path if allow_any_path else assert_private_store_path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.fingerprint = fingerprint
        self.encoder_info = encoder_info
        ensure_chroma_cache_capacity()
        self._client = chromadb.PersistentClient(
            path=str(self.path),
            settings=ChromaSettings(anonymized_telemetry=False, allow_reset=False),
        )

    # -- collections -------------------------------------------------------------------
    def _collection_metadata(self) -> dict[str, Any]:
        return {
            "hnsw:space": "cosine",
            "index_fingerprint": self.fingerprint,
            "encoder_name": str(self.encoder_info.get("name")),
            "encoder_revision": str(self.encoder_info.get("revision")),
            "encoder_dimension": int(self.encoder_info.get("dimension") or 0),
        }

    def _existing(self, name: str):
        try:
            return self._client.get_collection(name=name, embedding_function=None)
        except Exception:  # noqa: BLE001 - chromadb raises different types across versions
            return None

    def collection(self, source_type: str, *, create: bool = False):
        name = COLLECTIONS[source_type]
        existing = self._existing(name)
        if existing is not None:
            stored = (existing.metadata or {}).get("index_fingerprint")
            if stored != self.fingerprint:
                raise IndexMismatchError(
                    f"Collection '{name}' was built with index fingerprint {stored}, but the "
                    f"current encoder/chunking fingerprint is {self.fingerprint}. "
                    "Run: pcos-agent ingest --rebuild"
                )
            return existing
        if not create:
            raise IndexMismatchError(f"Collection '{name}' does not exist. Run: pcos-agent ingest")
        # embedding_function=None: Chroma must never embed text itself. Adds and queries
        # without explicit vectors fail instead of silently using a default model.
        return self._client.create_collection(
            name=name, metadata=self._collection_metadata(), embedding_function=None
        )

    def ensure_collections(self, *, rebuild: bool = False) -> list[str]:
        """Create both collections; drop them first when rebuilding or when stale."""
        dropped = []
        for source_type, name in COLLECTIONS.items():
            existing = self._existing(name)
            stale = existing is not None and (existing.metadata or {}).get("index_fingerprint") != self.fingerprint
            if existing is not None and (rebuild or stale):
                self._client.delete_collection(name)
                dropped.append(name)
            self.collection(source_type, create=True)
        return dropped

    def stored_fingerprints(self) -> dict[str, str | None]:
        out = {}
        for name in COLLECTIONS.values():
            existing = self._existing(name)
            out[name] = None if existing is None else (existing.metadata or {}).get("index_fingerprint")
        return out

    # -- documents ---------------------------------------------------------------------
    def document_hashes(self, source_type: str) -> dict[str, str]:
        """document_id -> source_sha256 for every document currently indexed."""
        result = self.collection(source_type).get(include=["metadatas"])
        hashes: dict[str, str] = {}
        for metadata in result.get("metadatas") or []:
            hashes[metadata["document_id"]] = metadata["source_sha256"]
        return hashes

    def replace_document(self, source_type: str, document_id: str, ids: list[str],
                         texts: list[str], metadatas: list[dict[str, Any]],
                         embeddings: list[list[float]]) -> None:
        if not (len(ids) == len(texts) == len(metadatas) == len(embeddings)):
            raise ValueError("ids, texts, metadatas and embeddings must have equal length")
        if len(set(ids)) != len(ids):
            raise ValueError(f"{document_id}: duplicate chunk IDs")
        metadatas = [sanitize_metadata(m, document_id) for m in metadatas]
        collection = self.collection(source_type)
        collection.delete(where={"document_id": document_id})
        for start in range(0, len(ids), 256):
            end = start + 256
            collection.add(
                ids=ids[start:end], documents=texts[start:end],
                metadatas=metadatas[start:end], embeddings=embeddings[start:end],
            )

    def backfill_sections(self, classify) -> int:
        """Add 'section' metadata to chunks indexed before it existed. Vectors are untouched."""
        updated = 0
        for source_type in COLLECTIONS:
            collection = self.collection(source_type)
            result = collection.get(include=["metadatas"])
            todo = [(i, m) for i, m in zip(result["ids"], result["metadatas"], strict=True) if "section" not in m]
            for start in range(0, len(todo), 256):
                batch = todo[start:start + 256]
                collection.update(
                    ids=[i for i, _ in batch],
                    metadatas=[{**m, "section": classify(m.get("heading", ""))} for _, m in batch],
                )
            updated += len(todo)
        return updated

    def missing_sections(self) -> int:
        return sum(
            1 for source_type in COLLECTIONS
            for m in self.collection(source_type).get(include=["metadatas"])["metadatas"]
            if "section" not in m
        )

    def delete_documents(self, source_type: str, document_ids: Iterable[str]) -> None:
        collection = self.collection(source_type)
        for document_id in document_ids:
            collection.delete(where={"document_id": document_id})

    # -- reads -------------------------------------------------------------------------
    def query(self, source_type: str, embedding: list[float], n_results: int,
              where: dict[str, Any] | None = None) -> list[Hit]:
        collection = self.collection(source_type)
        result = collection.query(
            query_embeddings=[embedding], n_results=n_results, where=where,
            include=["documents", "metadatas", "distances"],
        )
        return [
            Hit(chunk_id, text, metadata, float(distance))
            for chunk_id, text, metadata, distance in zip(
                result["ids"][0], result["documents"][0], result["metadatas"][0],
                result["distances"][0], strict=True,
            )
        ]

    def get_chunk(self, chunk_id: str) -> Hit | None:
        for source_type in COLLECTIONS:
            try:
                collection = self.collection(source_type)
            except IndexMismatchError:
                continue
            result = collection.get(ids=[chunk_id], include=["documents", "metadatas"])
            if result["ids"]:
                return Hit(result["ids"][0], result["documents"][0], result["metadatas"][0], 0.0)
        return None

    def all_chunks(self, source_type: str) -> list[Hit]:
        result = self.collection(source_type).get(include=["documents", "metadatas"])
        return [
            Hit(i, t, m, 0.0)
            for i, t, m in zip(result["ids"], result["documents"], result["metadatas"], strict=True)
        ]

    def count(self, source_type: str) -> int:
        return self.collection(source_type).count()
