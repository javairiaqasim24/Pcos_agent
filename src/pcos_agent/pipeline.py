from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime

from .config import PRIMARY_GUIDELINE_ID, Settings
from .exclusions import assess_exclusions, derive_overall_assessment
from .extraction import detect_missing, extract_evidence, is_adolescent
from .models import AuditTrace, Citation, CriterionAssessment
from .reasoning import LABELS, Reasoner, polarity_summary
from .validators import run_validators


def format_context(citations: list[Citation]) -> str:
    """Guideline excerpts for the LLM, each labelled with its citation."""
    return "\n\n".join(
        f"[{c.document_id} p.{c.page}] {c.heading + ': ' if c.heading else ''}{c.quote}"
        for c in citations
    )


def run_assessment(narrative: str, retriever, settings: Settings,
                   reasoner: Reasoner | None = None) -> AuditTrace:
    # Patient facts come from the narrative only. Retrieval runs afterwards and cannot
    # change evidence, missing information, exclusions or criterion status.
    evidence = extract_evidence(narrative)
    exclusions = assess_exclusions(narrative)
    missing_by_criterion = detect_missing(narrative, evidence, exclusions)
    reasoner = reasoner or Reasoner(
        settings.llm_base_url, settings.llm_model, settings.llm_timeout_seconds,
        settings.llm_model_digest_prefix,
    )
    assessments: dict[str, CriterionAssessment] = {}
    executions: dict[str, dict[str, object]] = {}
    for criterion in ("C1", "C2", "C3"):
        citations = retriever.criterion_citations(criterion)
        relevant = [e for e in evidence if e.criterion == criterion]
        finding = reasoner.assess(criterion, relevant, format_context(citations))
        executions[criterion] = {
            "mode": finding.execution_mode,
            "model": finding.model,
            "fallback_reason": finding.fallback_reason,
            "original_status": finding.original_status.value if finding.original_status else None,
            "correction_reason": finding.correction_reason,
            "evidence_polarity": polarity_summary(relevant),
        }
        assessments[criterion] = CriterionAssessment(
            criterion, LABELS[criterion], finding.status, finding.rationale,
            relevant, citations, missing_by_criterion[criterion],
        )
    overall = derive_overall_assessment(assessments, exclusions, evidence, is_adolescent(narrative))
    guidance = retriever.exclusion_guidance(exclusions)

    now = datetime.now(UTC)
    digest = hashlib.sha256((narrative + now.isoformat()).encode()).hexdigest()[:16]
    primary = retriever.entries[PRIMARY_GUIDELINE_ID]
    trace = AuditTrace(
        trace_id=f"pcos-{digest}", created_at=now.isoformat(),
        guideline={
            "document_id": primary.document_id, "title": primary.title, "version": primary.version,
            "doi": primary.doi, "source_url": primary.url, "sha256": primary.sha256,
        },
        input={"narrative": narrative, "sha256": hashlib.sha256(narrative.encode()).hexdigest()},
        extracted_evidence=evidence,
        missing_information=sorted({item for values in missing_by_criterion.values() for item in values}),
        assessments=assessments, validators=[],
        model={
            "provider": "ollama" if settings.llm_base_url else None,
            "configured_model": settings.llm_model if settings.llm_base_url else None,
            "pinned_digest_prefix": settings.llm_model_digest_prefix if settings.llm_base_url else None,
            "resolved_digest": reasoner.model_digest,
            "base_url": settings.llm_base_url,
            "temperature": 0,
            "criteria": executions,
        },
        warnings=[
            "Decision support only; not a diagnosis or substitute for clinician judgment.",
            "Case-report excerpts are secondary examples and are not authority for diagnostic rules.",
        ],
        exclusion_assessment=exclusions,
        overall_assessment=overall,
        corrections=[
            {
                "criterion": criterion,
                "original_status": execution["original_status"],
                "corrected_status": assessments[criterion].status.value,
                "reason": execution["correction_reason"],
            }
            for criterion, execution in executions.items()
            if execution["correction_reason"]
        ],
        exclusion_guidance=guidance,
        retrieval=retriever.describe(),
    )
    cited = sorted({c.document_id for _, c in trace.all_citations()})
    trace.sources = [retriever.entries[d].citation_metadata() for d in cited if d in retriever.entries]
    trace.citation_checks = [retriever.verify(loc, c) for loc, c in trace.all_citations()]
    run_validators(trace)
    return trace


def dumps_trace(trace: AuditTrace) -> str:
    return json.dumps(trace.to_dict(), indent=2, ensure_ascii=False)
