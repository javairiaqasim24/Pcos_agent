from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any


class CriterionStatus(StrEnum):
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    INDETERMINATE = "indeterminate"


@dataclass(frozen=True)
class Citation:
    """A retrieved excerpt that maps to one stored chunk and its PDF page(s)."""

    document_id: str
    page: int
    quote: str
    score: float = 0.0  # cosine similarity (1 - cosine distance)
    chunk_id: str = ""
    pages: tuple[int, ...] = ()
    title: str = ""
    source_type: str = "guideline"  # guideline | case_report
    authority: str = "authoritative"  # authoritative | secondary_example
    heading: str = ""
    disease: str = ""
    version: str = ""
    url: str = ""
    doi: str = ""
    pmcid: str = ""
    source_sha256: str = ""
    query: str = ""


@dataclass(frozen=True)
class Evidence:
    criterion: str
    polarity: str
    statement: str
    quote: str
    start: int
    end: int
    explicit: bool
    aspect: str = "criterion"


@dataclass
class CriterionAssessment:
    criterion: str
    label: str
    status: CriterionStatus
    rationale: str
    patient_evidence: list[Evidence] = field(default_factory=list)
    guideline_citations: list[Citation] = field(default_factory=list)
    missing_information: list[str] = field(default_factory=list)


@dataclass
class ValidationResult:
    name: str
    passed: bool
    errors: list[str] = field(default_factory=list)


@dataclass
class AuditTrace:
    trace_id: str
    created_at: str
    guideline: dict[str, Any]
    input: dict[str, Any]
    extracted_evidence: list[Evidence]
    missing_information: list[str]
    assessments: dict[str, CriterionAssessment]
    validators: list[ValidationResult]
    model: dict[str, Any]
    warnings: list[str]
    exclusion_assessment: dict[str, Any] = field(default_factory=dict)
    overall_assessment: dict[str, Any] = field(default_factory=dict)
    corrections: list[dict[str, Any]] = field(default_factory=list)
    validation_failures: list[dict[str, Any]] = field(default_factory=list)
    # Schema 2.0: multi-document retrieval provenance.
    sources: list[dict[str, Any]] = field(default_factory=list)
    retrieval: dict[str, Any] = field(default_factory=dict)
    exclusion_guidance: dict[str, Any] = field(default_factory=dict)
    citation_checks: list[dict[str, Any]] = field(default_factory=list)
    schema_version: str = "2.0"

    def all_citations(self) -> list[tuple[str, Citation]]:
        """(location, citation) for every citation anywhere in the trace."""
        found: list[tuple[str, Citation]] = []
        for key, assessment in self.assessments.items():
            found += [(f"assessments.{key}", c) for c in assessment.guideline_citations]
        for topic, block in self.exclusion_guidance.items():
            found += [(f"exclusion_guidance.{topic}.guideline", c) for c in block.get("guideline_citations", [])]
            found += [(f"exclusion_guidance.{topic}.case_reports", c) for c in block.get("case_report_examples", [])]
        return found

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
