"""Docling ingestion: unmodified PDF -> DoclingDocument -> page-linked chunks -> Chroma.

* The source PDF is only read, never modified. Its SHA-256 must match the manifest.
* Docling conversions are cached by PDF hash, so re-ingestion is deterministic and cheap.
* Every chunk must carry PDF page provenance; chunks without it are reported and NOT indexed.
* Chunk IDs are derived from document ID, chunk ordinal and chunk text, so unchanged
  documents produce identical IDs and re-running ingestion is idempotent.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .config import ChunkingConfig, Settings
from .sources import SourceEntry, verify_source

log = logging.getLogger(__name__)


@dataclass
class Chunk:
    chunk_id: str
    document_id: str
    ordinal: int
    text: str
    embed_text: str
    headings: list[str]
    pages: list[int]
    item_labels: list[str]
    has_table: bool

    def metadata(self, entry: SourceEntry, fingerprint: str) -> dict[str, Any]:
        meta = entry.citation_metadata()
        meta.update({
            "chunk_ordinal": self.ordinal,
            "heading": " > ".join(self.headings),
            "page_start": min(self.pages),
            "page_end": max(self.pages),
            "pages": ",".join(str(p) for p in self.pages),
            "has_table": self.has_table,
            "section": section_of(self.headings),
            "item_labels": ",".join(sorted(set(self.item_labels))),
            "index_fingerprint": fingerprint,
        })
        return meta


@dataclass
class DocumentReport:
    document_id: str
    path: str
    status: str = "pending"  # indexed | unchanged | failed | skipped
    conversion_status: str | None = None
    conversion_errors: list[str] = field(default_factory=list)
    pdf_pages: int | None = None
    pages_with_content: int | None = None
    pages_without_content: list[int] = field(default_factory=list)
    chunks_total: int = 0
    chunks_indexed: int = 0
    chunks_missing_provenance: list[dict[str, Any]] = field(default_factory=list)
    tables: int = 0
    qc: dict[str, Any] = field(default_factory=dict)
    seconds: float = 0.0


class _Progress:
    """Document/page counters with an ETA based on pages that actually needed processing."""

    def __init__(self, total_docs: int, total_pages: int) -> None:
        import time

        self._clock = time.perf_counter
        self.start = self._clock()
        self.total_docs, self.total_pages = total_docs, total_pages
        self.docs = self.pages = self.worked_pages = 0

    @staticmethod
    def _fmt(seconds: float) -> str:
        seconds = int(seconds)
        return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m" if seconds >= 3600 else f"{seconds // 60}m{seconds % 60:02d}s"

    def prefix(self) -> str:
        elapsed = self._clock() - self.start
        remaining = self.total_pages - self.pages
        if self.worked_pages:
            eta = "~" + self._fmt(elapsed / self.worked_pages * remaining) + " left"
        else:
            eta = "ETA after first document"
        pct = 100 * self.pages // max(self.total_pages, 1)
        return (f"[{self.docs}/{self.total_docs} docs | {self.pages}/{self.total_pages} pages {pct}% | "
                f"{self._fmt(elapsed)} elapsed | {eta}]")

    def step(self, pages: int, worked: bool = True) -> str:
        self.docs += 1
        self.pages += pages
        if worked:  # skipped/unchanged documents take ~no time, so they don't count toward the rate
            self.worked_pages += pages
        return self.prefix()


REFERENCE_HEADING_RE = re.compile(
    r"^\s*(?:\d+(?:\.\d+)*\.?\s*)?(?:references?(?: and notes)?|bibliography|literature cited|works cited)\s*:?\s*$",
    re.IGNORECASE,
)


def section_of(headings: list[str]) -> str:
    """'references' for bibliography chunks (kept for provenance, excluded from retrieval)."""
    return "references" if any(REFERENCE_HEADING_RE.match(h or "") for h in headings) else "body"


def stable_chunk_id(document_id: str, ordinal: int, text: str) -> str:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    return f"{document_id}:{ordinal:04d}:{digest}"


# -- Docling ---------------------------------------------------------------------------
def make_converter(chunking: ChunkingConfig):
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions()
    options.do_ocr = chunking.do_ocr  # sources are born-digital; OCR would only add noise
    options.do_table_structure = chunking.do_table_structure
    options.generate_page_images = False
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})


def convert_pdf(path: Path, sha256: str, cache_dir: Path, converter_factory: Callable[[], Any]):
    """Return (DoclingDocument, status, errors), using a hash-keyed JSON cache."""
    from docling_core.types.doc import DoclingDocument

    cache_dir.mkdir(parents=True, exist_ok=True)
    cached = cache_dir / f"{sha256}.json"
    status_file = cache_dir / f"{sha256}.status.json"
    if cached.exists() and status_file.exists():
        status = json.loads(status_file.read_text(encoding="utf-8"))
        return DoclingDocument.load_from_json(cached), status["status"], status["errors"]

    result = converter_factory().convert(path, raises_on_error=False)
    status = getattr(result.status, "value", str(result.status))
    errors = [str(getattr(e, "error_message", e)) for e in (result.errors or [])]
    document = result.document
    if document is not None and status in {"success", "partial_success"}:
        document.save_as_json(cached)
        status_file.write_text(json.dumps({"status": status, "errors": errors}), encoding="utf-8")
    return document, status, errors


def _item_pages(item) -> list[int]:
    return sorted({prov.page_no for prov in (getattr(item, "prov", None) or []) if prov.page_no})


def make_chunker(chunking: ChunkingConfig, tokenizer):
    from docling.chunking import HybridChunker
    from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer

    return HybridChunker(
        tokenizer=HuggingFaceTokenizer(tokenizer=tokenizer, max_tokens=chunking.max_tokens),
        merge_peers=chunking.merge_peers,
    )


def chunk_document(document, document_id: str, chunker) -> tuple[list[Chunk], list[dict[str, Any]]]:
    """Structure-aware chunks with page provenance. Returns (citable, missing_provenance)."""
    citable: list[Chunk] = []
    missing: list[dict[str, Any]] = []
    for ordinal, raw in enumerate(chunker.chunk(dl_doc=document)):
        text = raw.text.strip()
        if not text:
            continue
        items = list(getattr(raw.meta, "doc_items", None) or [])
        pages = sorted({page for item in items for page in _item_pages(item)})
        labels = [str(getattr(item.label, "value", item.label)) for item in items]
        headings = [h for h in (getattr(raw.meta, "headings", None) or []) if h]
        chunk = Chunk(
            chunk_id=stable_chunk_id(document_id, ordinal, text),
            document_id=document_id,
            ordinal=ordinal,
            text=text,
            embed_text=chunker.contextualize(chunk=raw),
            headings=headings,
            pages=pages,
            item_labels=labels,
            has_table="table" in labels,
        )
        if not pages:
            missing.append({"ordinal": ordinal, "chunk_id": chunk.chunk_id, "text": text[:160]})
            continue
        citable.append(chunk)
    return citable, missing


def page_coverage(document) -> tuple[int, list[int]]:
    """Pages of the PDF on which Docling placed no content item at all."""
    covered: set[int] = set()
    for item, _ in document.iterate_items():
        covered.update(_item_pages(item))
    total = len(document.pages)
    return total, sorted(set(range(1, total + 1)) - covered)


def export_markdown(document, destination: Path) -> None:
    """Optional human-review export with page-break markers. Not used by retrieval."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        text = document.export_to_markdown(page_break_placeholder="\n\n<!-- page break -->\n\n")
    except TypeError:  # older docling-core
        text = document.export_to_markdown()
    destination.write_text(text, encoding="utf-8")


# -- Orchestration -----------------------------------------------------------------------
def ingest(
    entries: Iterable[SourceEntry],
    settings: Settings,
    store,
    encoder,
    *,
    rebuild: bool = False,
    force: bool = False,
    only: set[str] | None = None,
    markdown_dir: Path | None = None,
    converter_factory: Callable[[], Any] | None = None,
    qc: Callable[..., dict[str, Any]] | None = None,
    progress: Callable[[str], None] = print,
) -> dict[str, Any]:
    import time

    from .qc import run_document_qc

    qc = qc or run_document_qc
    entries = list(entries)
    dropped = store.ensure_collections(rebuild=rebuild)
    backfilled = store.backfill_sections(lambda heading: section_of(heading.split(" > ")))
    if backfilled:
        progress(f"Tagged {backfilled} existing chunk(s) with section metadata (no re-embedding)")
    if dropped:
        progress(f"Rebuilding collections (fingerprint changed or --rebuild): {', '.join(dropped)}")
    converter_cache: dict[str, Any] = {}

    def factory():
        if "c" not in converter_cache:
            converter_cache["c"] = (converter_factory or (lambda: make_converter(settings.chunking)))()
        return converter_cache["c"]

    chunker = make_chunker(settings.chunking, encoder.tokenizer())
    reports: list[DocumentReport] = []

    indexable = [e for e in entries if e.split == "index"]
    never_index = {e.document_id for e in entries if e.split != "index"}
    # Remove documents that must not be in the index. Held-out/excluded documents are always
    # purged (evaluation isolation); documents absent from the manifest only on full runs.
    indexed_hashes: dict[str, dict[str, str]] = {}
    for source_type in ("guideline", "case_report"):
        present = store.document_hashes(source_type)
        wanted = {e.document_id for e in indexable if e.source_type == source_type}
        stale = set(present) & never_index if only is not None else set(present) - wanted
        if stale:
            store.delete_documents(source_type, sorted(stale))
            progress(f"Removed {len(stale)} {source_type} document(s) not in the index split: {sorted(stale)}")
        indexed_hashes[source_type] = {k: v for k, v in present.items() if k not in stale}

    selected = [e for e in indexable if not only or e.document_id in only]
    tracker = _Progress(len(selected), sum(e.pages or 1 for e in selected))
    progress(f"Ingesting {len(selected)} documents, {tracker.total_pages} PDF pages")

    for entry in selected:
        report = DocumentReport(entry.document_id, entry.path)
        reports.append(report)
        started = time.perf_counter()
        pages = entry.pages or 1
        try:
            pdf = verify_source(entry, settings.data_dir)
        except (FileNotFoundError, ValueError) as exc:
            report.status, report.conversion_errors = "failed", [str(exc)]
            progress(f"{tracker.step(pages, worked=False)} FAILED {entry.document_id}: {exc}")
            continue
        indexed_hash = indexed_hashes[entry.source_type].get(entry.document_id)
        if indexed_hash == entry.sha256 and not force and not markdown_dir:
            report.status = "unchanged"
            progress(f"{tracker.step(pages, worked=False)} unchanged {entry.document_id}")
            continue

        progress(f"{tracker.prefix()} converting {entry.document_id} ({pages} pages)...")
        document, status, errors = convert_pdf(pdf, entry.sha256, settings.cache_dir, factory)
        report.conversion_status, report.conversion_errors = status, errors
        if document is None or status not in {"success", "partial_success"}:
            report.status = "failed"
            progress(f"{tracker.step(pages)} FAILED {entry.document_id}: Docling status {status} {errors[:2]}")
            continue
        if markdown_dir:
            export_markdown(document, markdown_dir / f"{entry.document_id}.md")

        report.pdf_pages, empty = page_coverage(document)
        report.pages_without_content = empty
        report.pages_with_content = report.pdf_pages - len(empty)
        report.tables = len(getattr(document, "tables", []) or [])
        chunks, missing = chunk_document(document, entry.document_id, chunker)
        report.chunks_total = len(chunks) + len(missing)
        report.chunks_missing_provenance = missing
        report.qc = qc(entry, pdf, document, chunks)

        if not chunks:
            report.status = "failed"
            progress(f"{tracker.step(pages)} FAILED {entry.document_id}: no citable chunks")
            continue
        vectors = encoder.encode_passages([c.embed_text for c in chunks])
        store.replace_document(
            entry.source_type, entry.document_id,
            [c.chunk_id for c in chunks], [c.text for c in chunks],
            [c.metadata(entry, store.fingerprint) for c in chunks], vectors,
        )
        indexed_hashes[entry.source_type][entry.document_id] = entry.sha256
        report.chunks_indexed = len(chunks)
        report.status = "indexed"
        report.seconds = round(time.perf_counter() - started, 1)
        flags = []
        if missing:
            flags.append(f"{len(missing)} chunk(s) without page provenance NOT indexed")
        if empty:
            flags.append(f"{len(empty)} page(s) without extracted content")
        if report.qc.get("status") != "pass":
            flags.append(f"QC {report.qc.get('status')}")
        progress(
            f"{tracker.step(pages)} indexed {entry.document_id}: {len(chunks)} chunks, {report.tables} tables, "
            f"{report.seconds}s" + (f"  [{'; '.join(flags)}]" if flags else "")
        )

    summary = {
        "index_fingerprint": store.fingerprint,
        "encoder": encoder.describe(),
        "chunking": asdict(settings.chunking),
        "documents": [asdict(r) for r in reports],
        "counts": {
            status: sum(r.status == status for r in reports)
            for status in ("indexed", "unchanged", "failed")
        },
        "excluded_from_index": [
            {"document_id": e.document_id, "split": e.split, "reason": e.notes}
            for e in entries if e.split != "index"
        ],
        "qc_failures": [r.document_id for r in reports if r.qc and r.qc.get("status") == "fail"],
        "chunks_missing_provenance": sum(len(r.chunks_missing_provenance) for r in reports),
    }
    return summary


def audit(entries: Iterable[SourceEntry], settings: Settings, store, tokenizer,
          progress: Callable[[str], None] = print) -> dict[str, Any]:
    """Re-run QC for every indexed document from the Docling cache, without re-embedding.

    Also proves chunk determinism: chunk IDs regenerated from the cached conversion must
    equal the IDs stored in Chroma, and every stored chunk must carry page provenance.
    """
    from docling_core.types.doc import DoclingDocument

    from .qc import run_document_qc

    chunker = make_chunker(settings.chunking, tokenizer)
    stored: dict[str, list[str]] = {}
    for source_type in ("guideline", "case_report"):
        for hit in store.all_chunks(source_type):
            stored.setdefault(hit.metadata["document_id"], []).append(hit.chunk_id)
    results = []
    for entry in [e for e in entries if e.split == "index"]:
        pdf = verify_source(entry, settings.data_dir)
        cached = settings.cache_dir / f"{entry.sha256}.json"
        if not cached.exists():
            results.append({"document_id": entry.document_id, "error": "no cached conversion"})
            continue
        document = DoclingDocument.load_from_json(cached)
        chunks, missing = chunk_document(document, entry.document_id, chunker)
        pdf_pages, empty = page_coverage(document)
        qc = run_document_qc(entry, pdf, document, chunks)
        ids_match = sorted(c.chunk_id for c in chunks) == sorted(stored.get(entry.document_id, []))
        results.append({
            "document_id": entry.document_id, "source_type": entry.source_type,
            "pdf_pages": pdf_pages, "pages_without_content": empty,
            "chunks": len(chunks), "chunks_missing_provenance": len(missing),
            "tables": len(getattr(document, "tables", []) or []),
            "chunk_ids_match_index": ids_match, "qc": qc,
        })
        progress(f"{entry.document_id}: QC {qc['status']}, {len(chunks)} chunks, ids_match={ids_match}")
    return {
        "documents": results,
        "qc_status_counts": {s: sum(r.get("qc", {}).get("status") == s for r in results) for s in ("pass", "warn", "fail")},
        "chunk_id_mismatches": [r["document_id"] for r in results if not r.get("chunk_ids_match_index")],
        "chunks_missing_provenance": sum(r.get("chunks_missing_provenance", 0) for r in results),
        "documents_with_empty_pages": {r["document_id"]: r["pages_without_content"] for r in results if r.get("pages_without_content")},
    }
