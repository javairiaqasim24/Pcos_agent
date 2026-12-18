"""Evaluation-set leakage checks between held-out cases and the retrieval index.

A held-out evaluation case leaks if the retriever can return its own text. Checks:
1. identity  - no held-out/excluded manifest document is present in any Chroma collection;
2. hashes    - no indexed chunk carries the SHA-256 of a held-out PDF;
3. ids       - no indexed manifest entry shares a PMCID, PMID or DOI with a held-out entry;
4. text      - no indexed document shares many word 12-gram shingles with a held-out text
               (catches the same case published twice or copied into another source).
Shingles occurring in 3+ indexed documents are treated as boilerplate (licences, headers).
Reference lists are ignored on both sides: two papers citing the same article is not leakage.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from .sources import SourceEntry

SHINGLE = 12
BOILERPLATE_DOCS = 3
LEAK_SHINGLES = 25


def shingles(text: str, n: int = SHINGLE) -> set[int]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {
        int.from_bytes(hashlib.blake2b(" ".join(words[i:i + n]).encode(), digest_size=8).digest(), "big")
        for i in range(max(len(words) - n + 1, 0))
    }


REFERENCES_START_RE = re.compile(r"^\s*(?:references|bibliography|literature cited)\s*:?\s*$", re.IGNORECASE | re.MULTILINE)


def strip_references(text: str) -> str:
    """Drop the bibliography (from the last 'References' heading line) of a held-out PDF."""
    matches = list(REFERENCES_START_RE.finditer(text))
    return text[: matches[-1].start()] if matches else text


def load_eval_cases(path: Path) -> list[dict[str, Any]]:
    """Eval file: {"cases": [{"case_id": str, "narrative": str, "source_document_id": str?}]}."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    cases = payload["cases"] if isinstance(payload, dict) else payload
    for case in cases:
        if "case_id" not in case or "narrative" not in case:
            raise ValueError("Each evaluation case needs case_id and narrative")
    return cases


def _pdf_text(path: Path) -> str:
    from pypdf import PdfReader

    return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)


def check_leakage(store, entries: list[SourceEntry], data_dir: Path,
                  eval_cases: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    heldout = [e for e in entries if e.split == "heldout_eval"]
    not_indexable = {e.document_id for e in entries if e.split != "index"}
    indexed_entries = [e for e in entries if e.split == "index"]
    findings: list[dict[str, Any]] = []

    chunks = [hit for st in ("guideline", "case_report") for hit in store.all_chunks(st)]
    indexed_ids = {hit.metadata["document_id"] for hit in chunks}
    for document_id in sorted(indexed_ids & not_indexable):
        findings.append({"check": "identity", "document_id": document_id,
                         "detail": "held-out or excluded document is present in the index"})

    heldout_hashes = {e.sha256: e.document_id for e in heldout}
    for hit in chunks:
        sha = hit.metadata.get("source_sha256")
        if sha in heldout_hashes:
            findings.append({"check": "hash", "document_id": heldout_hashes[sha], "chunk_id": hit.chunk_id,
                             "detail": "indexed chunk comes from a held-out PDF"})

    for e in heldout:
        for other in indexed_entries:
            shared = [k for k in ("pmcid", "pmid", "doi")
                      if getattr(e, k) and getattr(e, k).lower() == (getattr(other, k) or "").lower()]
            if shared:
                findings.append({"check": "ids", "document_id": e.document_id, "indexed": other.document_id,
                                 "detail": f"shared identifier(s): {', '.join(shared)}"})

    # Text overlap.
    doc_shingles: dict[str, set[int]] = defaultdict(set)
    for hit in chunks:
        if hit.metadata.get("section") == "references":
            continue  # shared citations of the same paper are not case leakage
        doc_shingles[hit.metadata["document_id"]] |= shingles(hit.text)
    frequency: dict[int, int] = defaultdict(int)
    for values in doc_shingles.values():
        for value in values:
            frequency[value] += 1
    boilerplate = {value for value, count in frequency.items() if count >= BOILERPLATE_DOCS}

    probes: list[tuple[str, str]] = []
    for e in heldout:
        path = data_dir / e.path
        if path.exists():
            probes.append((e.document_id, strip_references(_pdf_text(path))))
    for case in eval_cases or []:
        probes.append((f"eval:{case['case_id']}", case["narrative"]))

    overlaps = []
    for probe_id, text in probes:
        probe = shingles(text) - boilerplate
        for document_id, values in doc_shingles.items():
            shared = len(probe & values)
            if shared:
                overlaps.append({"probe": probe_id, "indexed_document": document_id, "shared_shingles": shared})
            if shared >= LEAK_SHINGLES:
                findings.append({"check": "text", "document_id": probe_id, "indexed": document_id,
                                 "detail": f"{shared} shared {SHINGLE}-word shingles"})
    overlaps.sort(key=lambda item: -item["shared_shingles"])
    return {
        "ok": not findings,
        "heldout_documents": [e.document_id for e in heldout],
        "eval_cases": len(eval_cases or []),
        "indexed_documents": len(indexed_ids),
        "indexed_chunks": len(chunks),
        "parameters": {"shingle_words": SHINGLE, "boilerplate_min_docs": BOILERPLATE_DOCS,
                       "leak_threshold_shingles": LEAK_SHINGLES},
        "findings": findings,
        "largest_overlaps": overlaps[:10],
    }
