"""Ingestion quality control against the source PDF.

Docling output is checked against an independent text layer (pypdf) of the same unmodified
PDF, page by page:

* numeric values with clinical units in each chunk must occur on the chunk's cited page(s);
* numeric table cells must occur on the table's page;
* critical diagnostic cutoffs of authoritative guidelines must exist on known PDF pages AND
  be present in an indexed chunk whose page provenance includes one of those pages.

A failed critical cutoff makes the document's QC status "fail"; unit/table mismatches are
"warn". Results are written to the ingestion report for human review.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import PRIMARY_GUIDELINE_ID


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("μ", "µ").replace("–", "-").replace("—", "-").replace("’", "'")
    text = text.replace("ﬁ", "fi").replace("ﬂ", "fl")
    return re.sub(r"\s+", " ", text).strip().lower()


def squash(text: str) -> str:
    return re.sub(r"\s+", "", normalize(text))


UNIT_RE = re.compile(
    r"(?<![\w.])(?:[<>≤≥]\s*)?\d+(?:[.,]\d+)?\s*"
    r"(?:%|ml|days?|years?|nmol/l|pmol/l|miu/l|mu/l|µiu/ml|µg/l|ug/l|ng/ml|ng/dl|µg/dl|mg/dl|"
    r"mmol/l|iu/l|u/l|kg/m2|cm|mm|mhz|follicles?|weeks?|months?|hours?)(?![a-z])",
)


@dataclass(frozen=True)
class CriticalFact:
    name: str
    pattern: str
    pages: frozenset[int]


CRITICAL_FACTS: dict[str, tuple[CriticalFact, ...]] = {
    PRIMARY_GUIDELINE_ID: (
        CriticalFact("cycles >3y post menarche: <21 or >35 days", r"<\s*21 or\s*>\s*35 days", frozenset({27, 59, 238})),
        CriticalFact("cycles 1-3y post menarche: <21 or >45 days", r"<\s*21 or\s*>\s*45 days", frozenset({27, 59, 238})),
        CriticalFact("<8 cycles per year", r"<\s*8 cycles per year", frozenset({27, 59, 238})),
        CriticalFact(">90 days for any one cycle", r">\s*90 days for any one cycle", frozenset({27, 59, 238})),
        CriticalFact("FNPO >=20 in at least one ovary", r"fnpo\)?\s*≥\s*20 in at least one ovary", frozenset({30, 66})),
        CriticalFact("OV >=10 ml or FNPS >=10", r"≥\s*10\s*ml or follicle number per section \(fnps\)\s*≥\s*10", frozenset({30, 66})),
        CriticalFact("mFG >=4-6 indicates hirsutism", r"≥\s*4\s*-\s*6", frozenset({239})),
        CriticalFact("AMH not in adolescents", r"amh should not yet be used in adolescents", frozenset({32, 70, 71, 72})),
    ),
}


def pdf_page_texts(path: Path) -> dict[int, str]:
    from pypdf import PdfReader

    return {i + 1: (page.extract_text() or "") for i, page in enumerate(PdfReader(path).pages)}


def _found_on(token: str, pages: list[int], squashed: dict[int, str]) -> str:
    if any(token in squashed.get(p, "") for p in pages):
        return "verified"
    neighbours = {q for p in pages for q in (p - 1, p + 1)} - set(pages)
    if any(token in squashed.get(p, "") for p in neighbours):
        return "adjacent_page"
    return "not_found"


URL_RE = re.compile(r"(?:https?://|www\.|doi\.org/)\S+|\S*%[0-9a-f]{2}\S*")


def check_units(chunks, squashed: dict[int, str]) -> dict[str, Any]:
    counts = {"verified": 0, "adjacent_page": 0, "not_found": 0}
    problems = []
    for chunk in chunks:
        # URLs and percent-encoded links ("%2824%29") are not clinical values.
        text = URL_RE.sub(" ", normalize(chunk.text))
        for match in UNIT_RE.finditer(text):
            token = re.sub(r"\s+", "", match.group(0))
            result = _found_on(token, chunk.pages, squashed)
            counts[result] += 1
            if result != "verified" and len(problems) < 25:
                problems.append({"chunk_id": chunk.chunk_id, "pages": chunk.pages, "value": token, "result": result})
    return {"counts": counts, "problems": problems}


def check_tables(document, squashed: dict[int, str]) -> dict[str, Any]:
    tables = []
    for index, table in enumerate(getattr(document, "tables", []) or []):
        pages = sorted({prov.page_no for prov in (table.prov or [])})
        cells = [c.text for c in (getattr(table.data, "table_cells", None) or []) if re.search(r"\d", c.text or "")]
        checked = [squash(c) for c in cells if squash(c)]
        hits = sum(1 for c in checked if any(c in squashed.get(p, "") for p in pages))
        tables.append({
            "table": index,
            "pages": pages,
            "numeric_cells": len(checked),
            "verified_cells": hits,
            "ok": bool(pages) and (not checked or hits / len(checked) >= 0.9),
        })
    return {"tables": tables, "flagged": [t for t in tables if not t["ok"]]}


def check_critical_facts(document_id: str, chunks, page_texts: dict[int, str]) -> list[dict[str, Any]]:
    results = []
    for fact in CRITICAL_FACTS.get(document_id, ()):
        regex = re.compile(fact.pattern)
        source_pages = sorted(p for p in fact.pages if regex.search(normalize(page_texts.get(p, ""))))
        chunk_hits = [
            {"chunk_id": c.chunk_id, "pages": c.pages}
            for c in chunks
            if regex.search(normalize(c.text)) and set(c.pages) & fact.pages
        ]
        results.append({
            "fact": fact.name,
            "source_pages": source_pages,
            "in_source_pdf": bool(source_pages),
            "indexed_chunks": chunk_hits[:5],
            "ok": bool(source_pages) and bool(chunk_hits),
        })
    return results


def run_document_qc(entry, pdf_path: Path, document, chunks) -> dict[str, Any]:
    page_texts = pdf_page_texts(pdf_path)
    squashed = {p: squash(t) for p, t in page_texts.items()}
    units = check_units(chunks, squashed)
    tables = check_tables(document, squashed)
    facts = check_critical_facts(entry.document_id, chunks, page_texts)
    total_units = sum(units["counts"].values())
    unit_miss_rate = units["counts"]["not_found"] / total_units if total_units else 0.0
    if any(not f["ok"] for f in facts):
        status = "fail"
    elif unit_miss_rate > 0.02 or tables["flagged"]:
        status = "warn"
    else:
        status = "pass"
    return {
        "status": status,
        "pdf_text_pages": len(page_texts),
        "units": units,
        "unit_not_found_rate": round(unit_miss_rate, 4),
        "tables": tables,
        "critical_facts": facts,
    }
