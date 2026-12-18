"""Dense retrieval with topic routing and citation verification.

Routing policy
* C1/C2/C3 retrieve ONLY from the primary PCOS guideline (authority for diagnostic rules).
* Exclusion topics retrieve from the relevant endocrine guidelines (authoritative).
* Case reports are retrieved only as secondary examples for triggered exclusion topics.
  They are never sent to the reasoning model and never used for rules or thresholds.
* Retrieved text never alters patient evidence, missing information or criterion status.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .config import PRIMARY_GUIDELINE_ID, Settings
from .models import Citation
from .sources import SourceEntry
from .vectorstore import Hit, VectorStore

CRITERION_QUERIES: dict[str, tuple[str, ...]] = {
    "C1": (
        "Definition of irregular menstrual cycles and ovulatory dysfunction by years post menarche "
        "for the diagnosis of PCOS",
    ),
    "C2": (
        "Clinical hyperandrogenism assessment: hirsutism and the modified Ferriman-Gallwey score "
        "threshold for PCOS diagnosis",
        "Biochemical hyperandrogenism: which androgen measurements and assays should be used "
        "to diagnose PCOS",
    ),
    "C3": (
        "Ultrasound thresholds for polycystic ovarian morphology in adults: follicle number per "
        "ovary and ovarian volume",
        "Serum AMH as an alternative to ultrasound for polycystic ovarian morphology in adults, "
        "not in adolescents",
    ),
}


@dataclass(frozen=True)
class ExclusionTopic:
    name: str
    query: str
    guideline_diseases: tuple[str, ...]
    case_report_diseases: tuple[str, ...]
    tests: tuple[str, ...] = ()
    red_flags: tuple[str, ...] = ()


EXCLUSION_TOPICS: tuple[ExclusionTopic, ...] = (
    ExclusionTopic(
        "thyroid_disease",
        "Thyroid function testing with TSH to identify thyroid disease causing menstrual "
        "irregularity",
        ("hypothyroidism", "hyperthyroidism"), ("thyroid_disease",), tests=("TSH",),
    ),
    ExclusionTopic(
        "hyperprolactinemia",
        "Evaluation of elevated serum prolactin and causes of hyperprolactinemia",
        ("hyperprolactinemia",), ("hyperprolactinemia",), tests=("prolactin",),
        red_flags=("galactorrhea",),
    ),
    ExclusionTopic(
        "nonclassic_cah",
        "Screening for nonclassic congenital adrenal hyperplasia with 17-hydroxyprogesterone in "
        "women with hyperandrogenism",
        ("congenital_adrenal_hyperplasia", "androgen_excess", "hirsutism"), ("nonclassic_cah",),
        tests=("17-hydroxyprogesterone",),
    ),
    ExclusionTopic(
        "ovarian_insufficiency_or_hypogonadism",
        "FSH and estradiol to distinguish primary ovarian insufficiency from hypothalamic "
        "amenorrhea in the evaluation of amenorrhea",
        ("primary_ovarian_insufficiency", "amenorrhea_evaluation", "functional_hypothalamic_amenorrhea"),
        ("primary_ovarian_insufficiency", "functional_hypothalamic_amenorrhea"), tests=("FSH",),
    ),
    ExclusionTopic(
        "pregnancy",
        "Exclude pregnancy first in the evaluation of amenorrhea",
        ("amenorrhea_evaluation",), (), red_flags=("pregnancy",),
    ),
    ExclusionTopic(
        "androgen_secreting_tumour",
        "Rapidly progressive virilization or markedly elevated testosterone suggesting an "
        "androgen-secreting ovarian or adrenal tumour",
        ("androgen_excess", "hirsutism"), ("androgen_secreting_tumor", "ovarian_hyperthecosis"),
        red_flags=("rapid_virilization", "virilization", "marked_androgen_elevation", "ovarian_or_adrenal_mass"),
    ),
    ExclusionTopic(
        "exogenous_androgen",
        "Exogenous androgen or medication exposure as a cause of hyperandrogenism",
        ("androgen_excess", "hirsutism"), ("medication_related",), red_flags=("exogenous_androgen",),
    ),
    ExclusionTopic(
        "cushing_syndrome",
        "Initial tests to diagnose Cushing syndrome in patients with suggestive clinical features",
        ("cushing_syndrome",), ("cushing_syndrome",),
        red_flags=("cushing_syndrome", "cushing_feature_cluster", "cortisol_excess"),
    ),
    ExclusionTopic(
        "functional_hypothalamic_amenorrhea",
        "Diagnosis of functional hypothalamic amenorrhea with low weight, exercise and low "
        "gonadotropins",
        ("functional_hypothalamic_amenorrhea", "amenorrhea_evaluation"),
        ("functional_hypothalamic_amenorrhea",), red_flags=("hypothalamic_feature_cluster",),
    ),
)

QUOTE_LIMIT = 700


def make_quote(text: str, limit: int = QUOTE_LIMIT) -> str:
    """Verbatim prefix of the chunk text, cut at a sentence or word boundary."""
    if len(text) <= limit:
        return text
    cut = text[:limit]
    sentence = max(cut.rfind(". "), cut.rfind(".\n"))
    if sentence > limit // 2:
        return cut[: sentence + 1]
    space = cut.rfind(" ")
    return cut[:space] if space > 0 else cut


def _pages(meta: dict[str, Any]) -> tuple[int, ...]:
    return tuple(int(p) for p in str(meta.get("pages", "")).split(",") if p.strip())


class Retriever:
    def __init__(self, store: VectorStore, encoder, entries: list[SourceEntry], settings: Settings) -> None:
        self.store = store
        self.encoder = encoder
        self.settings = settings
        self.entries = {e.document_id: e for e in entries}
        self._query_cache: dict[str, list[float]] = {}
        # Fail fast: both collections must exist and match the current fingerprint.
        self.counts = {st: store.count(st) for st in ("guideline", "case_report")}
        if store.missing_sections():
            raise RuntimeError("Index lacks section metadata; run: pcos-agent ingest (no re-embedding needed)")

    # -- core ----------------------------------------------------------------------------
    def _embed(self, query: str) -> list[float]:
        if query not in self._query_cache:
            self._query_cache[query] = self.encoder.encode_queries([query])[0]
        return self._query_cache[query]

    def search(self, source_type: str, queries: tuple[str, ...] | list[str], top_k: int,
               where: dict[str, Any] | None) -> list[Citation]:
        # Reference-list chunks stay in the store for provenance but are never retrieved.
        body = {"section": "body"}
        where = {"$and": [where, body]} if where else body
        best: dict[str, tuple[Hit, str]] = {}
        for query in queries:
            for hit in self.store.query(source_type, self._embed(query), top_k, where):
                if hit.chunk_id not in best or hit.distance < best[hit.chunk_id][0].distance:
                    best[hit.chunk_id] = (hit, query)
        ranked = sorted(best.values(), key=lambda pair: (pair[0].distance, pair[0].chunk_id))[:top_k]
        return [self._citation(hit, query) for hit, query in ranked]

    @staticmethod
    def _citation(hit: Hit, query: str) -> Citation:
        meta = hit.metadata
        pages = _pages(meta)
        return Citation(
            document_id=meta["document_id"],
            page=pages[0] if pages else 0,
            quote=make_quote(hit.text),
            score=round(hit.similarity, 4),
            chunk_id=hit.chunk_id,
            pages=pages,
            title=meta.get("title", ""),
            source_type=meta.get("source_type", ""),
            authority=meta.get("authority", ""),
            heading=meta.get("heading", ""),
            disease=meta.get("disease", ""),
            version=meta.get("version", ""),
            url=meta.get("url", ""),
            doi=meta.get("doi", ""),
            pmcid=meta.get("pmcid", ""),
            source_sha256=meta.get("source_sha256", ""),
            query=query,
        )

    # -- routed retrieval -----------------------------------------------------------------
    def criterion_citations(self, criterion: str) -> list[Citation]:
        return self.search(
            "guideline", CRITERION_QUERIES[criterion], self.settings.retrieval_top_k,
            {"document_id": PRIMARY_GUIDELINE_ID},
        )

    @staticmethod
    def triggered_topics(exclusions: dict[str, Any]) -> dict[str, list[str]]:
        """Exclusion topics that need guidance, with the textual reason for each."""
        triggered: dict[str, list[str]] = {}
        routine = exclusions.get("routine_tests", {})
        flags = {flag["kind"] for flag in exclusions.get("red_flags", [])}
        for topic in EXCLUSION_TOPICS:
            reasons = [
                f"{test} {routine[test]['state']}" for test in topic.tests
                if test in routine and routine[test]["state"] != "normal"
            ]
            reasons += [f"red flag: {flag}" for flag in topic.red_flags if flag in flags]
            if reasons:
                triggered[topic.name] = reasons
        return triggered

    def exclusion_guidance(self, exclusions: dict[str, Any]) -> dict[str, Any]:
        guidance: dict[str, Any] = {}
        topics = {t.name: t for t in EXCLUSION_TOPICS}
        for name, reasons in self.triggered_topics(exclusions).items():
            topic = topics[name]
            guideline = self.search(
                "guideline", (topic.query,), self.settings.exclusion_top_k,
                {"disease": {"$in": list(topic.guideline_diseases)}},
            )
            cases: list[Citation] = []
            if topic.case_report_diseases and self.settings.case_report_top_k > 0:
                # One excerpt per report: examples should come from different cases.
                pool = self.search(
                    "case_report", (topic.query,), self.settings.case_report_top_k * 4,
                    {"disease": {"$in": list(topic.case_report_diseases)}},
                )
                seen: set[str] = set()
                for citation in pool:
                    if citation.document_id not in seen and len(cases) < self.settings.case_report_top_k:
                        seen.add(citation.document_id)
                        cases.append(citation)
            guidance[name] = {
                "triggered_by": reasons,
                "guideline_citations": guideline,
                "case_report_examples": cases,
                "case_report_role": (
                    "secondary illustrative examples only; not authority for diagnostic rules, "
                    "thresholds or this patient's findings"
                ),
            }
        return guidance

    # -- verification -----------------------------------------------------------------------
    def verify(self, location: str, citation: Citation) -> dict[str, Any]:
        """Independently re-read the cited chunk from Chroma and check it against the manifest."""
        errors: list[str] = []
        chunk = self.store.get_chunk(citation.chunk_id) if citation.chunk_id else None
        entry = self.entries.get(citation.document_id)
        if chunk is None:
            errors.append("chunk_id not found in vector store")
        else:
            meta = chunk.metadata
            if citation.quote not in chunk.text:
                errors.append("quote is not verbatim text of the cited chunk")
            if meta.get("document_id") != citation.document_id:
                errors.append("chunk belongs to a different document")
            if citation.page not in _pages(meta):
                errors.append(f"page {citation.page} is not in chunk pages {_pages(meta)}")
            if meta.get("index_fingerprint") != self.store.fingerprint:
                errors.append("chunk was indexed with a different encoder/chunking fingerprint")
        if entry is None:
            errors.append("document is not in the source manifest")
        else:
            if entry.split != "index":
                errors.append(f"document split is {entry.split}, not index")
            if entry.sha256 != citation.source_sha256:
                errors.append("source SHA-256 differs from manifest")
            if entry.pages and not 1 <= citation.page <= entry.pages:
                errors.append(f"page {citation.page} outside PDF page range 1..{entry.pages}")
        return {
            "location": location,
            "chunk_id": citation.chunk_id,
            "document_id": citation.document_id,
            "page": citation.page,
            "ok": not errors,
            "errors": errors,
        }

    def describe(self) -> dict[str, Any]:
        return {
            "method": "dense",
            "encoder": self.encoder.describe(),
            "vector_store": "chromadb.PersistentClient",
            "store_path": str(self.store.path),
            "index_fingerprint": self.store.fingerprint,
            "collections": {"guideline": "guidelines", "case_report": "case_reports"},
            "collection_counts": self.counts,
            "routing": {
                "criteria": f"document_id == {PRIMARY_GUIDELINE_ID}",
                "exclusions": "disease-filtered endocrine guidelines",
                "case_reports": "secondary examples for triggered exclusion topics only",
                "excluded_sections": "reference lists (section == references)",
            },
        }


_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")


def ungrounded_numbers(text: str, *allowed_sources: str) -> list[str]:
    """Numbers in text that appear in none of the allowed sources (patient evidence, excerpts)."""
    text = re.sub(r"\bC[123]\b", "", text)  # criterion identifiers are not numeric claims
    allowed = set(_NUMBER_RE.findall(" ".join(allowed_sources)))
    return sorted({n for n in _NUMBER_RE.findall(text) if n not in allowed})
