from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass
from typing import Any

from .models import CriterionStatus, Evidence
from .retrieval import ungrounded_numbers

LABELS = {
    "C1": "Ovulatory dysfunction / irregular menstrual cycles",
    "C2": "Clinical or biochemical hyperandrogenism",
    "C3": "Polycystic ovarian morphology or adult AMH alternative",
}


@dataclass(frozen=True)
class ReasonedFinding:
    status: CriterionStatus
    rationale: str
    execution_mode: str
    model: str | None = None
    fallback_reason: str | None = None
    original_status: CriterionStatus | None = None
    correction_reason: str | None = None


def polarity_summary(evidence: list[Evidence]) -> dict[str, list[str]]:
    summary: dict[str, set[str]] = {}
    for item in evidence:
        if item.explicit:
            summary.setdefault(item.aspect, set()).add(item.polarity)
    return {aspect: sorted(values) for aspect, values in sorted(summary.items())}


def status_from_evidence(criterion: str, evidence: list[Evidence]) -> tuple[CriterionStatus, str]:
    """Deterministic criterion status required by explicit evidence polarity."""
    summary = polarity_summary(evidence)
    if not summary:
        return CriterionStatus.INDETERMINATE, "No explicit criterion evidence is available."
    if any(set(values) == {"negative", "positive"} for values in summary.values()):
        return CriterionStatus.INDETERMINATE, "The same criterion aspect has conflicting positive and negative evidence."
    positives = {aspect for aspect, values in summary.items() if "positive" in values}
    negatives = {aspect for aspect, values in summary.items() if "negative" in values}
    uncertain = {aspect for aspect, values in summary.items() if "uncertain" in values}
    if "criterion" in positives and "criterion" in negatives:
        return CriterionStatus.INDETERMINATE, "Explicit whole-criterion evidence is contradictory."
    if "criterion" in positives:
        return CriterionStatus.SUPPORTED, "Explicit evidence supports the criterion."
    if "criterion" in negatives:
        if positives:
            return CriterionStatus.INDETERMINATE, "Whole-criterion negative evidence conflicts with positive feature evidence."
        return CriterionStatus.UNSUPPORTED, "Explicit evidence refutes the criterion."
    if criterion == "C2":
        if positives:
            return CriterionStatus.SUPPORTED, "Clinical or biochemical positive evidence supports the OR criterion."
        if {"clinical", "biochemical"}.issubset(negatives):
            return CriterionStatus.UNSUPPORTED, "Both clinical and biochemical hyperandrogenism are explicitly negative."
        return CriterionStatus.INDETERMINATE, "Only one hyperandrogenism pathway is explicitly negative; the other remains unknown."
    if positives and negatives:
        return CriterionStatus.INDETERMINATE, "Positive and negative criterion evidence conflict."
    if positives:
        return CriterionStatus.SUPPORTED, "Explicit positive evidence supports the criterion."
    if uncertain:
        return CriterionStatus.INDETERMINATE, "The available evidence lacks a validated threshold or method-specific interpretation."
    return CriterionStatus.UNSUPPORTED, "Explicit negative evidence refutes the criterion."


class ModelUnavailableError(RuntimeError):
    """The configured Ollama model is missing or does not match the pinned digest."""


class Reasoner:
    """Deterministic by default; optionally delegates constrained synthesis to a local LLM.

    The LLM never decides a status: the deterministic polarity policy does. The LLM only
    explains it, using guideline excerpts. A rationale containing numbers that appear in
    neither the patient evidence nor the supplied excerpts is replaced (it would be an
    inferred finding or an invented threshold).
    """

    def __init__(self, base_url: str | None, model: str, timeout: int = 600,
                 digest_prefix: str | None = None, num_ctx: int = 8192) -> None:
        self.base_url, self.model, self.timeout = base_url, model, timeout
        self.digest_prefix = digest_prefix
        self.num_ctx = num_ctx
        self.model_digest: str | None = None
        self._availability_error: str | None = None
        self._checked = False

    @property
    def mode(self) -> str:
        return "ollama" if self.base_url else "deterministic"

    def check_model(self) -> None:
        """Confirm the exact model tag (and digest, if pinned) is installed in Ollama."""
        if self._checked:
            if self._availability_error:
                raise ModelUnavailableError(self._availability_error)
            return
        self._checked = True
        try:
            url = self.base_url.rstrip("/") + "/api/tags"
            with urllib.request.urlopen(url, timeout=10) as response:
                models = json.load(response).get("models", [])
            match = next((m for m in models if m.get("name") == self.model or m.get("model") == self.model), None)
            if match is None:
                raise ModelUnavailableError(
                    f"Ollama model {self.model} is not installed; run: ollama pull {self.model}"
                )
            self.model_digest = match.get("digest")
            if self.digest_prefix and not str(self.model_digest).startswith(self.digest_prefix):
                raise ModelUnavailableError(
                    f"Ollama model {self.model} digest {str(self.model_digest)[:12]} does not match "
                    f"pinned {self.digest_prefix}"
                )
        except ModelUnavailableError as exc:
            self._availability_error = str(exc)
            raise
        except Exception as exc:
            self._availability_error = f"{type(exc).__name__}: {exc}"
            raise ModelUnavailableError(self._availability_error) from exc

    def assess(self, criterion: str, evidence: list[Evidence], context: str) -> ReasonedFinding:
        relevant = [e for e in evidence if e.criterion == criterion and e.explicit]
        if self.base_url:
            try:
                self.check_model()
                return self._llm_assess(criterion, relevant, context)
            except Exception as exc:
                fallback = self._deterministic(criterion, relevant)
                return ReasonedFinding(
                    fallback.status,
                    fallback.rationale,
                    "deterministic_fallback",
                    self.model,
                    f"{type(exc).__name__}: {exc}",
                )
        return self._deterministic(criterion, relevant)

    @staticmethod
    def _deterministic(criterion: str, relevant: list[Evidence]) -> ReasonedFinding:
        status, rationale = status_from_evidence(criterion, relevant)
        return ReasonedFinding(status, rationale, "deterministic")

    def _llm_assess(self, criterion: str, evidence: list[Evidence], context: str) -> ReasonedFinding:
        required_status, policy_reason = status_from_evidence(criterion, evidence)
        prompt = {
            "criterion": criterion,
            "label": LABELS[criterion],
            "patient_evidence": [e.__dict__ for e in evidence],
            "evidence_polarity_summary": polarity_summary(evidence),
            "required_status_from_deterministic_polarity_policy": required_status.value,
            "guideline_excerpts": context,
            "rules": [
                "Use only supplied explicit patient evidence.",
                "Guideline excerpts state general rules; they are never evidence about this patient. "
                "Never infer, assume or report a patient finding or test result that is not in "
                "patient_evidence, even if an excerpt mentions it.",
                "If patient evidence is missing, say it is missing; do not fill the gap from the excerpts.",
                "Cite excerpts by their [document_id p.page] label when explaining a rule.",
                "The polarity field is authoritative: positive supports a criterion feature; negative refutes that feature.",
                "Never describe negative evidence such as no hirsutism, normal testosterone, regular cycles, normal ovarian morphology, or below-threshold ultrasound values as positive support.",
                "SUPPORTED requires adequate positive evidence. UNSUPPORTED requires adequate explicit negative evidence. INDETERMINATE is required when evidence is absent, incomplete, ambiguous, conflicting, or methodologically inadequate.",
                "For C2, clinical OR biochemical positive evidence supports the criterion; to call C2 unsupported, both pathways or the whole criterion must be explicitly negative.",
                f"The deterministic polarity policy requires status={required_status.value}. Return exactly that status and explain it without reversing polarity.",
                "Return JSON with status and rationale only.",
            ],
        }
        schema: dict[str, Any] = {
            "type": "object",
            "properties": {
                "status": {"type": "string", "enum": [status.value for status in CriterionStatus]},
                "rationale": {"type": "string"},
            },
            "required": ["status", "rationale"],
            "additionalProperties": False,
        }
        body = json.dumps({
            "model": self.model,
            "stream": False,
            "format": schema,
            "options": {"temperature": 0, "seed": 0, "num_ctx": self.num_ctx},
            "messages": [{"role": "user", "content": json.dumps(prompt, ensure_ascii=False)}],
        }).encode()
        url = self.base_url.rstrip("/") + "/api/chat"
        request = urllib.request.Request(url, data=body, method="POST", headers={
            "Content-Type": "application/json"
        })
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            payload = json.load(response)
        result = json.loads(payload["message"]["content"])
        original = CriterionStatus(result["status"])
        rationale = str(result["rationale"])
        evidence_text = " ".join(e.quote for e in evidence)
        unsupported_numbers = ungrounded_numbers(rationale, evidence_text, context)
        if original == required_status and unsupported_numbers:
            return ReasonedFinding(
                required_status,
                f"Rationale replaced by grounding guard. {policy_reason}",
                "ollama_corrected",
                self.model,
                original_status=original,
                correction_reason=(
                    "LLM rationale contained numbers absent from patient evidence and guideline "
                    f"excerpts: {', '.join(unsupported_numbers)}"
                ),
            )
        if original != required_status:
            reason = (
                f"LLM status {original.value} violated deterministic polarity policy requiring "
                f"{required_status.value}: {policy_reason}"
            )
            return ReasonedFinding(
                required_status,
                f"Corrected by polarity guard. {policy_reason}",
                "ollama_corrected",
                self.model,
                original_status=original,
                correction_reason=reason,
            )
        return ReasonedFinding(
            required_status, rationale, "ollama", self.model, original_status=original
        )

