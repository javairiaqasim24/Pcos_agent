from __future__ import annotations

from .exclusions import derive_overall_assessment
from .extraction import is_adolescent
from .models import AuditTrace, CriterionStatus, ValidationResult
from .reasoning import polarity_summary, status_from_evidence


def validate_grounding(trace: AuditTrace) -> ValidationResult:
    errors: list[str] = []
    for key, assessment in trace.assessments.items():
        if not assessment.guideline_citations:
            errors.append(f"{key}: no page-level guideline citation")
        for citation in assessment.guideline_citations:
            if citation.page < 1 or not citation.quote.strip():
                errors.append(f"{key}: invalid page citation")
        if assessment.status != CriterionStatus.INDETERMINATE and not assessment.patient_evidence:
            errors.append(f"{key}: determinate status lacks patient evidence")
    return ValidationResult("evidence_grounding", not errors, errors)


def validate_explicitness(trace: AuditTrace) -> ValidationResult:
    errors: list[str] = []
    narrative = trace.input["narrative"]
    for evidence in trace.extracted_evidence:
        if not evidence.explicit:
            errors.append(f"{evidence.criterion}: inferred evidence is prohibited")
        elif narrative[evidence.start:evidence.end].strip() != evidence.quote:
            errors.append(f"{evidence.criterion}: quote offsets do not match source narrative")
    return ValidationResult("explicitness", not errors, errors)


def validate_assessment_adequacy(trace: AuditTrace) -> ValidationResult:
    errors: list[str] = []
    if set(trace.assessments) != {"C1", "C2", "C3"}:
        errors.append("Assessments must contain exactly C1, C2, and C3")
    for key, assessment in trace.assessments.items():
        polarities = {e.polarity for e in assessment.patient_evidence if e.explicit}
        if not polarities and assessment.status != CriterionStatus.INDETERMINATE:
            errors.append(f"{key}: missing evidence must yield indeterminate")
        required, _ = status_from_evidence(
            key, [e for e in assessment.patient_evidence if e.explicit]
        )
        if assessment.status != required:
            errors.append(
                f"{key}: assessment status {assessment.status.value} is inadequate; "
                f"polarity-aware policy requires {required.value}"
            )
        if not assessment.rationale.strip():
            errors.append(f"{key}: rationale is empty")
    return ValidationResult("assessment_adequacy", not errors, errors)


def validate_polarity_consistency(trace: AuditTrace) -> ValidationResult:
    """Reject assessment labels that contradict explicit evidence polarity."""
    errors: list[str] = []
    for key, assessment in trace.assessments.items():
        explicit = [item for item in assessment.patient_evidence if item.explicit]
        required, reason = status_from_evidence(key, explicit)
        if assessment.status != required:
            errors.append(
                f"{key}: status {assessment.status.value} contradicts polarity policy "
                f"requiring {required.value}; evidence={polarity_summary(explicit)}; {reason}"
            )
    return ValidationResult("polarity_consistency", not errors, errors)


def validate_overall_consistency(trace: AuditTrace) -> ValidationResult:
    expected = derive_overall_assessment(
        trace.assessments, trace.exclusion_assessment, trace.extracted_evidence,
        is_adolescent(trace.input.get("narrative", "")),
    )
    actual = trace.overall_assessment
    errors = []
    if actual.get("status") != expected["status"]:
        errors.append(
            f"overall: status {actual.get('status')} contradicts deterministic text-only "
            f"policy requiring {expected['status']}"
        )
    if actual.get("exclusion_state") != trace.exclusion_assessment.get("state"):
        errors.append("overall: exclusion state does not match exclusion assessment")
    return ValidationResult("overall_consistency", not errors, errors)


def validate_citation_grounding(trace: AuditTrace) -> ValidationResult:
    """Every citation must have an independent store/manifest check that passed."""
    errors: list[str] = []
    checks = {(c["location"], c["chunk_id"]): c for c in trace.citation_checks}
    for location, citation in trace.all_citations():
        check = checks.get((location, citation.chunk_id))
        if check is None:
            errors.append(f"{location}: citation {citation.chunk_id or '<no chunk id>'} was not verified")
        elif not check["ok"]:
            errors.append(f"{location}: {citation.chunk_id}: {'; '.join(check['errors'])}")
        if citation.page not in citation.pages:
            errors.append(f"{location}: page {citation.page} not among chunk pages {list(citation.pages)}")
    return ValidationResult("citation_grounding", not errors, errors)


def validate_source_routing(trace: AuditTrace) -> ValidationResult:
    """Criteria cite only the primary guideline; case reports are never authoritative."""
    errors: list[str] = []
    primary = trace.guideline.get("document_id")
    for key, assessment in trace.assessments.items():
        for citation in assessment.guideline_citations:
            if citation.document_id != primary or citation.source_type != "guideline":
                errors.append(f"{key}: cites {citation.document_id} ({citation.source_type}); only {primary} is allowed")
    for topic, block in trace.exclusion_guidance.items():
        for citation in block.get("guideline_citations", []):
            if citation.source_type != "guideline" or citation.authority != "authoritative":
                errors.append(f"exclusion {topic}: non-guideline source {citation.document_id} used as guidance")
        for citation in block.get("case_report_examples", []):
            if citation.source_type != "case_report" or citation.authority != "secondary_example":
                errors.append(f"exclusion {topic}: case-report slot holds {citation.document_id} ({citation.source_type})")
    return ValidationResult("source_routing", not errors, errors)


def validate_no_literature_inference(trace: AuditTrace) -> ValidationResult:
    """Patient facts must be recomputable from the narrative alone, ignoring retrieval."""
    from .exclusions import assess_exclusions
    from .extraction import detect_missing, extract_evidence

    errors: list[str] = []
    narrative = trace.input["narrative"]
    evidence = extract_evidence(narrative)
    if evidence != trace.extracted_evidence:
        errors.append("extracted evidence differs from narrative-only extraction")
    exclusions = assess_exclusions(narrative)
    missing = detect_missing(narrative, evidence, exclusions)
    for key, assessment in trace.assessments.items():
        if assessment.missing_information != missing[key]:
            errors.append(f"{key}: missing information differs from narrative-only detection")
        if any(e.criterion != key for e in assessment.patient_evidence):
            errors.append(f"{key}: patient evidence from another criterion")
    if exclusions["state"] != trace.exclusion_assessment.get("state"):
        errors.append("exclusion state differs from narrative-only assessment")
    return ValidationResult("no_literature_inference", not errors, errors)


VALIDATORS = (
    validate_grounding,
    validate_explicitness,
    validate_assessment_adequacy,
    validate_polarity_consistency,
    validate_overall_consistency,
    validate_citation_grounding,
    validate_source_routing,
    validate_no_literature_inference,
)


def run_validators(trace: AuditTrace) -> None:
    trace.validators = [validator(trace) for validator in VALIDATORS]
    trace.validation_failures = [
        {"validator": result.name, "errors": result.errors}
        for result in trace.validators
        if not result.passed
    ]

