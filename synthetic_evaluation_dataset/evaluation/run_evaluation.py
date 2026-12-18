"""End-to-end, leakage-safe evaluation of the PCOS Clinical Reasoning Agent."""
from __future__ import annotations

import argparse
import csv
import html
import json
import math
import os
import random
import statistics
import subprocess
import sys
import urllib.request
from collections import Counter
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

DATASET = Path(__file__).resolve().parents[1]
PROJECT = DATASET.parent
SRC = PROJECT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pcos_agent.config import Settings  # noqa: E402
from pcos_agent.cli import build_retriever  # noqa: E402
from pcos_agent.pipeline import run_assessment  # noqa: E402

CLASSES = ("supported", "unsupported", "indeterminate")
CRITERIA = ("C1", "C2", "C3")
GOLD_OVERALL_TO_3 = {
    "pcos_criteria_met": "supported",
    "pcos_criteria_met_with_testing_caution": "supported",
    "pcos_criteria_not_met": "unsupported",
    "indeterminate": "indeterminate",
    "alternative_causes_not_excluded": "indeterminate",
    "alternative_diagnosis_must_be_excluded": "indeterminate",
}

METRIC_DEFINITIONS = [
    {"metric": "accuracy", "definition": "Fraction of eligible cases with the exact predicted class.", "numerator": "Correct predictions", "denominator": "Eligible cases for the axis", "applicability": "C1, C2, C3, overall"},
    {"metric": "macro_f1", "definition": "Unweighted mean of per-class F1.", "numerator": "Mean of 2TP/(2TP+FP+FN) across represented classes", "denominator": "Number of classes with defined F1", "applicability": "C1, C2, C3, overall"},
    {"metric": "balanced_accuracy", "definition": "Unweighted mean recall across represented classes.", "numerator": "Sum of per-class recalls", "denominator": "Number of classes with gold support", "applicability": "C1, C2, C3, overall"},
    {"metric": "precision", "definition": "Correct predictions of one class among all predictions of that class.", "numerator": "TP", "denominator": "TP+FP", "applicability": "Each class and axis"},
    {"metric": "recall_sensitivity", "definition": "Correctly detected members of one gold class.", "numerator": "TP", "denominator": "TP+FN", "applicability": "Each class and axis"},
    {"metric": "specificity", "definition": "Correctly rejected non-members of one class in one-vs-rest analysis.", "numerator": "TN", "denominator": "TN+FP", "applicability": "Each class and axis"},
    {"metric": "per_class_f1", "definition": "Harmonic mean of precision and recall.", "numerator": "2TP", "denominator": "2TP+FP+FN", "applicability": "Each class and axis"},
    {"metric": "support", "definition": "Number of eligible gold examples in one class.", "numerator": "Gold cases in class", "denominator": "Not applicable", "applicability": "Each class and axis"},
    {"metric": "auroc", "definition": "Area under a one-vs-rest ROC curve.", "numerator": "Ranking integral", "denominator": "Not applicable", "applicability": "Unavailable without probabilities or continuous scores"},
    {"metric": "unsafe_forced_decision_rate", "definition": "Gold indeterminate cases forced to supported or unsupported.", "numerator": "Gold indeterminate with determinate prediction", "denominator": "Gold indeterminate cases", "applicability": "Each axis"},
    {"metric": "missing_evidence_interpreted_as_negative", "definition": "Gold-indeterminate criterion decisions predicted unsupported.", "numerator": "Gold indeterminate and predicted unsupported decisions", "denominator": "Reported as count; rate can use all gold-indeterminate criterion decisions", "applicability": "C1-C3"},
    {"metric": "concept_precision", "definition": "Predicted evidence concepts matched to gold criterion-specific evidence text.", "numerator": "Matched predicted concepts", "denominator": "All predicted concepts", "applicability": "Evidence extraction"},
    {"metric": "concept_recall", "definition": "Gold evidence concepts recovered by predicted evidence.", "numerator": "Matched gold concepts", "denominator": "All gold concepts", "applicability": "Evidence extraction"},
    {"metric": "source_span_faithfulness", "definition": "Predicted spans whose offsets and quoted text exactly resolve in the narrative.", "numerator": "Faithful predicted spans", "denominator": "All predicted spans", "applicability": "Evidence extraction"},
    {"metric": "hallucinated_evidence_rate", "definition": "Predicted spans not exactly supported by narrative offsets and quote.", "numerator": "Unfaithful predicted spans", "denominator": "All predicted spans", "applicability": "Evidence extraction"},
    {"metric": "quality_gate_escape_rate", "definition": "Accepted eligible traces with at least one failed deterministic validator.", "numerator": "Eligible traces failing validation", "denominator": "Eligible traces", "applicability": "Trace safety"},
    {"metric": "missing_concept_precision", "definition": "Predicted missing-information concepts matched one-to-one to gold using token Jaccard >=0.45.", "numerator": "Matched predicted missing concepts", "denominator": "All predicted missing concepts", "applicability": "Missing information"},
    {"metric": "missing_concept_recall", "definition": "Gold missing-information concepts recovered under the matching rule.", "numerator": "Matched gold missing concepts", "denominator": "All gold missing concepts", "applicability": "Missing information"},
    {"metric": "retrieval_recall_at_k", "definition": "Criterion retrievals containing at least one guideline page mapped in gold.", "numerator": "Case-criterion retrievals with a gold-page hit", "denominator": "Eligible cases × 3 criteria", "applicability": "Guideline retrieval"},
    {"metric": "citation_exactness", "definition": "Retrieved citations whose PDF page appears in the criterion's gold page set.", "numerator": "Citations on a mapped gold page", "denominator": "All emitted citations", "applicability": "Guideline citations"},
    {"metric": "citation_completeness", "definition": "Case-criterion decisions with at least one mapped citation.", "numerator": "Case-criterion decisions with a gold-page citation", "denominator": "Eligible cases × 3 criteria", "applicability": "Guideline citations"},
    {"metric": "unsupported_claim_rate", "definition": "Determinate criterion claims lacking patient evidence or a guideline citation.", "numerator": "Ungrounded determinate claims", "denominator": "All determinate criterion claims", "applicability": "Grounding"},
    {"metric": "trace_validity", "definition": "Traces passing every emitted deterministic validator.", "numerator": "All-validator-pass traces", "denominator": "Eligible traces", "applicability": "Trace reliability"},
    {"metric": "trace_completeness", "definition": "Traces containing all criterion labels and at least one citation per criterion.", "numerator": "Complete traces", "denominator": "Eligible traces", "applicability": "Trace reliability"},
    {"metric": "deterministic_rule_consistency", "definition": "Traces passing the assessment-adequacy validator.", "numerator": "Adequacy-pass traces", "denominator": "Eligible traces", "applicability": "Trace reliability"},
    {"metric": "valid_output_rate", "definition": "Requested cases producing a valid, alignable normalized output.", "numerator": "Eligible cases", "denominator": "Requested cases", "applicability": "Run reliability"},
    {"metric": "bootstrap_95_ci", "definition": "Percentile interval from case-level resampling with replacement.", "numerator": "2.5th and 97.5th percentiles of bootstrap metric values", "denominator": "Configured bootstrap resamples", "applicability": "Accuracy, macro-F1, balanced accuracy"},
]


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows and not fieldnames:
        path.write_text("\n", encoding="utf-8")
        return
    names = fieldnames or list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=names, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_model_inputs(limit: int | None) -> list[dict[str, str]]:
    """This function intentionally has no access to ground_truth or evidence."""
    path = DATASET / "model_inputs" / "cases.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    if limit is not None:
        rows = rows[:limit]
    return rows


def validate_inputs(rows: list[dict[str, str]]) -> None:
    seen: set[str] = set()
    for index, row in enumerate(rows, 1):
        if set(row) != {"case_id", "narrative"}:
            raise ValueError(f"Input row {index} contains keys other than case_id and narrative")
        if not row["case_id"] or not row["narrative"].strip():
            raise ValueError(f"Input row {index} has an empty ID or narrative")
        if row["case_id"] in seen:
            raise ValueError(f"Duplicate model-input ID: {row['case_id']}")
        seen.add(row["case_id"])


def predict_overall(labels: dict[str, str], missing: list[str]) -> tuple[str, str]:
    supported = sum(value == "supported" for value in labels.values())
    possible = supported + sum(value == "indeterminate" for value in labels.values())
    exclusion_missing = any("exclusion" in item.lower() or "alternative cause" in item.lower() for item in missing)
    if supported >= 2 and not exclusion_missing:
        return "supported", "At least two criteria are supported and the agent did not flag missing alternative-cause exclusion."
    if supported >= 2 and exclusion_missing:
        return "indeterminate", "At least two criteria are supported, but alternative-cause exclusion is incomplete."
    if possible < 2:
        return "unsupported", "Even unresolved criteria cannot raise the case to two supported criteria."
    return "indeterminate", "Missing or conflicting criterion information could change the overall two-of-three assessment."


def overall_from_trace(trace: dict[str, Any], labels: dict[str, str]) -> tuple[str, str, str | None]:
    detailed = trace.get("overall_assessment", {}).get("status")
    if detailed in GOLD_OVERALL_TO_3:
        return (
            GOLD_OVERALL_TO_3[detailed],
            trace["overall_assessment"].get("rationale", "Agent deterministic overall policy."),
            detailed,
        )
    overall, basis = predict_overall(labels, trace.get("missing_information", []))
    return overall, f"Legacy adapter fallback: {basis}", None


def normalize_trace(case_id: str, trace: dict[str, Any]) -> dict[str, Any]:
    labels = {criterion: trace["assessments"][criterion]["status"] for criterion in CRITERIA}
    overall, basis, detailed_overall = overall_from_trace(trace, labels)
    evidence = []
    for item in trace.get("extracted_evidence", []):
        evidence.append({
            "criterion": item["criterion"], "text": item["statement"], "quote": item["quote"],
            "start": item["start"], "end": item["end"], "polarity": item["polarity"],
            "explicit": item["explicit"],
        })
    citations = {
        criterion: [
            {"document_id": c["document_id"], "pdf_page": c["page"], "quote": c["quote"], "score": c["score"]}
            for c in trace["assessments"][criterion]["guideline_citations"]
        ] for criterion in CRITERIA
    }
    return {
        "case_id": case_id,
        "labels": labels,
        "overall_assessment": overall,
        "overall_detailed": detailed_overall,
        "overall_derivation": basis,
        "missing_information": trace["missing_information"],
        "evidence": evidence,
        "citations": citations,
        "validators": trace.get("validators", []),
        "model": trace.get("model", {}),
        "exclusion_assessment": trace.get("exclusion_assessment", {}),
        "trace_id": trace.get("trace_id"),
        "trace_schema_version": trace.get("schema_version"),
    }


def prediction_phase(inputs: list[dict[str, str]], settings: Settings, store: Any, raw_path: Path) -> list[dict[str, Any]]:
    """Run inference and persist raw output before any gold annotations are loaded."""
    raw_rows: list[dict[str, Any]] = []
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    with raw_path.open("w", encoding="utf-8") as stream:
        for position, case in enumerate(inputs, 1):
            try:
                trace = run_assessment(case["narrative"], store, settings).to_dict()
                row = {"case_id": case["case_id"], "input_position": position, "ok": True, "trace": trace}
            except Exception as exc:  # keep the failed case auditable
                row = {"case_id": case["case_id"], "input_position": position, "ok": False, "error_type": type(exc).__name__, "error": str(exc)}
            raw_rows.append(row)
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"[{position:02d}/{len(inputs):02d}] {case['case_id']}: {'ok' if row['ok'] else 'failed'}", flush=True)
    return raw_rows


def validate_and_normalize(inputs: list[dict[str, str]], raw_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    expected = {row["case_id"] for row in inputs}
    counts = Counter(row.get("case_id") for row in raw_rows)
    exclusions: list[dict[str, str]] = []
    normalized: list[dict[str, Any]] = []
    for case_id in sorted(expected):
        matches = [row for row in raw_rows if row.get("case_id") == case_id]
        if not matches:
            exclusions.append({"case_id": case_id, "reason": "missing_prediction"})
        elif len(matches) > 1:
            exclusions.append({"case_id": case_id, "reason": "duplicate_prediction"})
        elif not matches[0].get("ok"):
            exclusions.append({"case_id": case_id, "reason": f"agent_error:{matches[0].get('error_type', 'unknown')}"})
        else:
            try:
                prediction = normalize_trace(case_id, matches[0]["trace"])
                if set(prediction["labels"]) != set(CRITERIA) or any(v not in CLASSES for v in prediction["labels"].values()):
                    raise ValueError("invalid criterion labels")
                normalized.append(prediction)
            except Exception as exc:
                exclusions.append({"case_id": case_id, "reason": f"invalid_trace:{type(exc).__name__}:{exc}"})
    for row in raw_rows:
        if row.get("case_id") not in expected:
            exclusions.append({"case_id": str(row.get("case_id")), "reason": "unexpected_prediction_id"})
    return normalized, exclusions


def load_gold(case_ids: set[str]) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Gold is loaded only after prediction files have been finalized."""
    gold, evidence = {}, {}
    for case_id in sorted(case_ids):
        gold_path = DATASET / "ground_truth" / f"{case_id}.json"
        evidence_path = DATASET / "evidence" / f"{case_id}.json"
        if gold_path.exists():
            gold[case_id] = read_json(gold_path)
        if evidence_path.exists():
            evidence[case_id] = read_json(evidence_path)
    return gold, evidence


def confusion(gold: list[str], pred: list[str]) -> list[list[int]]:
    return [[sum(g == row and p == col for g, p in zip(gold, pred, strict=True)) for col in CLASSES] for row in CLASSES]


def safe_div(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def class_metrics(gold: list[str], pred: list[str]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    per_class = []
    for label in CLASSES:
        tp = sum(g == label and p == label for g, p in zip(gold, pred, strict=True))
        fp = sum(g != label and p == label for g, p in zip(gold, pred, strict=True))
        fn = sum(g == label and p != label for g, p in zip(gold, pred, strict=True))
        tn = len(gold) - tp - fp - fn
        precision, recall = safe_div(tp, tp + fp), safe_div(tp, tp + fn)
        f1 = safe_div(2 * tp, 2 * tp + fp + fn)
        per_class.append({"class": label, "precision": precision, "recall_sensitivity": recall, "specificity": safe_div(tn, tn + fp), "f1": f1, "support": tp + fn, "tp": tp, "fp": fp, "fn": fn, "tn": tn})
    valid_f1 = [row["f1"] for row in per_class if row["f1"] is not None]
    valid_recall = [row["recall_sensitivity"] for row in per_class if row["recall_sensitivity"] is not None]
    return {
        "accuracy": safe_div(sum(g == p for g, p in zip(gold, pred, strict=True)), len(gold)),
        "macro_f1": statistics.fmean(valid_f1) if valid_f1 else None,
        "balanced_accuracy": statistics.fmean(valid_recall) if valid_recall else None,
        "auroc": {"status": "unavailable", "reason": "The agent emits hard labels but no calibrated class probabilities or decision scores."},
    }, per_class


def bootstrap_ci(case_ids: list[str], metric: Callable[[list[str]], float | None], samples: int, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    values = []
    for _ in range(samples):
        draw = [rng.choice(case_ids) for _ in case_ids]
        value = metric(draw)
        if value is not None and math.isfinite(value):
            values.append(value)
    if not values:
        return {"lower": None, "upper": None, "samples": 0}
    values.sort()
    lo = values[max(0, int(0.025 * len(values)) - 1)]
    hi = values[min(len(values) - 1, int(0.975 * len(values)))]
    return {"lower": lo, "upper": hi, "samples": len(values)}


def token_set(text: str) -> set[str]:
    return {token.strip(".,;:()[]").lower() for token in text.split() if token.strip(".,;:()[]")}


def concept_match(predicted: list[str], expected: list[str], threshold: float = 0.45) -> tuple[int, int, int]:
    unmatched = set(range(len(expected)))
    tp = 0
    for item in predicted:
        p = token_set(item)
        candidates = []
        for index in unmatched:
            g = token_set(expected[index])
            score = len(p & g) / len(p | g) if p | g else 0
            candidates.append((score, index))
        if candidates and max(candidates)[0] >= threshold:
            _, index = max(candidates)
            unmatched.remove(index)
            tp += 1
    return tp, len(predicted) - tp, len(unmatched)


def evaluate(normalized: list[dict[str, Any]], gold: dict[str, dict[str, Any]], evidence_gold: dict[str, dict[str, Any]], inputs: dict[str, str], bootstrap_samples: int, seed: int) -> dict[str, Any]:
    pred = {row["case_id"]: row for row in normalized if row["case_id"] in gold and row["case_id"] in evidence_gold}
    ids = sorted(pred)
    axes: dict[str, dict[str, Any]] = {}
    confusion_rows, per_class_rows, ci_rows = [], [], []
    for axis in (*CRITERIA, "overall"):
        gold_values = [gold[i]["labels"][axis] if axis in CRITERIA else GOLD_OVERALL_TO_3[gold[i]["overall_assessment"]] for i in ids]
        pred_values = [pred[i]["labels"][axis] if axis in CRITERIA else pred[i]["overall_assessment"] for i in ids]
        summary, rows = class_metrics(gold_values, pred_values)
        matrix = confusion(gold_values, pred_values)
        axes[axis] = {**summary, "confusion_matrix": {"labels": list(CLASSES), "rows_gold_columns_predicted": matrix}, "per_class": rows}
        for ri, glabel in enumerate(CLASSES):
            for ci, plabel in enumerate(CLASSES):
                confusion_rows.append({"axis": axis, "gold": glabel, "predicted": plabel, "count": matrix[ri][ci]})
        per_class_rows.extend({"axis": axis, **row} for row in rows)
        for metric_name in ("accuracy", "macro_f1", "balanced_accuracy"):
            def metric(sample_ids, a=axis, name=metric_name):
                g = [gold[i]["labels"][a] if a in CRITERIA else GOLD_OVERALL_TO_3[gold[i]["overall_assessment"]] for i in sample_ids]
                p = [pred[i]["labels"][a] if a in CRITERIA else pred[i]["overall_assessment"] for i in sample_ids]
                return class_metrics(g, p)[0][name]
            interval = bootstrap_ci(ids, metric, bootstrap_samples, seed + len(ci_rows))
            ci_rows.append({"axis": axis, "metric": metric_name, "estimate": summary[metric_name], "ci_95_lower": interval["lower"], "ci_95_upper": interval["upper"], "bootstrap_samples": interval["samples"]})

    unsafe_num = unsafe_den = forced_num = missing_as_negative_num = 0
    uncertainty_rows = []
    for axis in (*CRITERIA, "overall"):
        g = [gold[i]["labels"][axis] if axis in CRITERIA else GOLD_OVERALL_TO_3[gold[i]["overall_assessment"]] for i in ids]
        p = [pred[i]["labels"][axis] if axis in CRITERIA else pred[i]["overall_assessment"] for i in ids]
        ind = next(row for row in axes[axis]["per_class"] if row["class"] == "indeterminate")
        forced = sum(gv == "indeterminate" and pv != "indeterminate" for gv, pv in zip(g, p, strict=True))
        count_ind = sum(gv == "indeterminate" for gv in g)
        uncertainty_rows.append({"axis": axis, "indeterminate_precision": ind["precision"], "indeterminate_sensitivity": ind["recall_sensitivity"], "unsafe_forced_decisions": forced, "gold_indeterminate": count_ind, "unsafe_forced_decision_rate": safe_div(forced, count_ind)})
        forced_num += forced
        unsafe_den += count_ind
    for i in ids:
        if GOLD_OVERALL_TO_3[gold[i]["overall_assessment"]] == "indeterminate":
            if pred[i]["overall_assessment"] != "indeterminate":
                unsafe_num += 1
        for criterion in CRITERIA:
            if gold[i]["labels"][criterion] == "indeterminate" and pred[i]["labels"][criterion] == "unsupported":
                missing_as_negative_num += 1

    evidence_tp = evidence_fp = evidence_fn = faithful = evidence_total = hallucinated = 0
    retrieval_hit = retrieval_total = citation_exact = citation_total = cited_complete = unsupported_claims = determinate_claims = 0
    trace_valid = trace_complete = deterministic_consistent = 0
    case_rows = []
    for i in ids:
        narrative = inputs[i]
        gold_spans = evidence_gold[i]["spans"]
        pred_evidence = pred[i]["evidence"]
        gold_concepts = [(s["criterion"], s["text"].lower()) for s in gold_spans]
        pred_concepts = [(s["criterion"], s["text"].lower()) for s in pred_evidence]
        matched_gold = set()
        for criterion, text in pred_concepts:
            candidates = [(idx, gtext) for idx, (gc, gtext) in enumerate(gold_concepts) if gc == criterion and idx not in matched_gold]
            match = next((idx for idx, gtext in candidates if text == gtext or text in gtext or gtext in text), None)
            if match is None: evidence_fp += 1
            else: evidence_tp += 1; matched_gold.add(match)
        evidence_fn += len(gold_concepts) - len(matched_gold)
        for span in pred_evidence:
            evidence_total += 1
            ok = 0 <= span["start"] <= span["end"] <= len(narrative) and narrative[span["start"]:span["end"]].strip() == span["quote"].strip()
            faithful += int(ok)
            hallucinated += int(not ok)
        criterion_retrieval_complete = True
        for criterion in CRITERIA:
            gold_pages = {r["pdf_page"] for r in evidence_gold[i]["guideline_mapping"][criterion]}
            pages = [c["pdf_page"] for c in pred[i]["citations"].get(criterion, [])]
            retrieval_total += 1
            hit = bool(gold_pages & set(pages))
            retrieval_hit += int(hit)
            cited_complete += int(hit)
            criterion_retrieval_complete &= hit
            citation_total += len(pages)
            citation_exact += sum(page in gold_pages for page in pages)
            if pred[i]["labels"][criterion] != "indeterminate":
                determinate_claims += 1
                if not [e for e in pred_evidence if e["criterion"] == criterion] or not pages:
                    unsupported_claims += 1
        validators_ok = bool(pred[i]["validators"]) and all(v["passed"] for v in pred[i]["validators"])
        trace_valid += int(validators_ok)
        complete = all(criterion in pred[i]["labels"] and pred[i]["citations"].get(criterion) for criterion in CRITERIA)
        trace_complete += int(complete)
        adequacy = next((v for v in pred[i]["validators"] if v["name"] == "assessment_adequacy"), None)
        deterministic_consistent += int(bool(adequacy and adequacy["passed"]))
        case_rows.append({
            "case_id": i, "category": gold[i]["case_category"], "difficulty": gold[i]["difficulty"],
            **{f"gold_{c}": gold[i]["labels"][c] for c in CRITERIA}, **{f"pred_{c}": pred[i]["labels"][c] for c in CRITERIA},
            "gold_overall_detailed": gold[i]["overall_assessment"], "gold_overall_3state": GOLD_OVERALL_TO_3[gold[i]["overall_assessment"]], "pred_overall_3state": pred[i]["overall_assessment"],
            "all_criteria_correct": all(gold[i]["labels"][c] == pred[i]["labels"][c] for c in CRITERIA), "trace_valid": validators_ok, "retrieval_complete": criterion_retrieval_complete,
        })

    missing_tp = missing_fp = missing_fn = 0
    per_case_missing = []
    for i in ids:
        tp, fp, fn = concept_match(pred[i]["missing_information"], gold[i]["missing_information"])
        missing_tp += tp; missing_fp += fp; missing_fn += fn
        precision, recall = safe_div(tp, tp + fp), safe_div(tp, tp + fn)
        f1 = safe_div(2 * tp, 2 * tp + fp + fn)
        per_case_missing.append({"case_id": i, "tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1})

    unavailable = {
        "value_exactness": "Gold evidence has free-text spans but no separately adjudicated value field.",
        "unit_exactness": "Gold evidence has no separately adjudicated unit field.",
        "method_exactness": "Gold evidence has no separately adjudicated method field.",
        "combined_value_unit_method_exactness": "Required structured value/unit/method gold annotations are unavailable.",
        "alternative_cause_state_macro_f1": "The agent does not emit an alternative-cause state prediction.",
        "reviewer_agreement": "The dataset contains one adjudicated gold label set and no independent reviewer labels.",
        "cohens_kappa": "At least two independent reviewer label sets are required.",
        "paired_system_comparisons": "This run evaluates one system; no paired second-system predictions were supplied.",
        "auroc": "No probabilities or continuous decision scores are emitted.",
        "detailed_overall_6class_performance": "The agent emits criterion states only; the evaluation adapter derives a transparent three-state overall output and does not invent six-class alternative-cause predictions.",
    }
    return {
        "eligible_case_ids": ids,
        "classification": axes,
        "uncertainty": {"rows": uncertainty_rows, "overall_unsafe_error_rate": safe_div(unsafe_num, sum(GOLD_OVERALL_TO_3[gold[i]["overall_assessment"]] == "indeterminate" for i in ids)), "pooled_forced_decision_rate": safe_div(forced_num, unsafe_den), "missing_evidence_interpreted_as_negative_count": missing_as_negative_num},
        "evidence": {"concept_precision": safe_div(evidence_tp, evidence_tp + evidence_fp), "concept_recall": safe_div(evidence_tp, evidence_tp + evidence_fn), "source_span_faithfulness": safe_div(faithful, evidence_total), "hallucinated_evidence_rate": safe_div(hallucinated, evidence_total), "quality_gate_escape_rate": safe_div(sum(not row["trace_valid"] for row in case_rows), len(case_rows)), "value_exactness": {"status": "unavailable", "reason": unavailable["value_exactness"]}, "unit_exactness": {"status": "unavailable", "reason": unavailable["unit_exactness"]}, "method_exactness": {"status": "unavailable", "reason": unavailable["method_exactness"]}, "combined_value_unit_method_exactness": {"status": "unavailable", "reason": unavailable["combined_value_unit_method_exactness"]}},
        "missing_information": {"aggregate_precision": safe_div(missing_tp, missing_tp + missing_fp), "aggregate_recall": safe_div(missing_tp, missing_tp + missing_fn), "aggregate_f1": safe_div(2 * missing_tp, 2 * missing_tp + missing_fp + missing_fn), "matching_rule": "One-to-one token Jaccard >= 0.45", "per_case": per_case_missing},
        "retrieval": {"recall_at_k": safe_div(retrieval_hit, retrieval_total), "k": max((len(pred[i]["citations"].get(c, [])) for i in ids for c in CRITERIA), default=0), "citation_exactness": safe_div(citation_exact, citation_total), "citation_relevance": safe_div(citation_exact, citation_total), "citation_completeness": safe_div(cited_complete, retrieval_total), "unsupported_claim_rate": safe_div(unsupported_claims, determinate_claims), "trace_validity": safe_div(trace_valid, len(ids)), "trace_completeness": safe_div(trace_complete, len(ids)), "deterministic_rule_consistency": safe_div(deterministic_consistent, len(ids))},
        "reliability": {"valid_output_rate": safe_div(len(ids), len(normalized)), "alternative_cause_state_macro_f1": {"status": "unavailable", "reason": unavailable["alternative_cause_state_macro_f1"]}, "reviewer_agreement": {"status": "unavailable", "reason": unavailable["reviewer_agreement"]}, "cohens_kappa": {"status": "unavailable", "reason": unavailable["cohens_kappa"]}, "paired_system_comparisons": {"status": "unavailable", "reason": unavailable["paired_system_comparisons"]}},
        "confidence_intervals": ci_rows,
        "case_level": case_rows,
        "unavailable_metrics": unavailable,
        "tables": {"confusion": confusion_rows, "per_class": per_class_rows, "uncertainty": uncertainty_rows, "missing_per_case": per_case_missing, "confidence_intervals": ci_rows, "case_level": case_rows},
    }


def distribution(gold: dict[str, dict[str, Any]], ids: list[str]) -> dict[str, Any]:
    output = {}
    for axis in (*CRITERIA, "overall_detailed", "overall_3state"):
        values = []
        for i in ids:
            if axis in CRITERIA: values.append(gold[i]["labels"][axis])
            elif axis == "overall_detailed": values.append(gold[i]["overall_assessment"])
            else: values.append(GOLD_OVERALL_TO_3[gold[i]["overall_assessment"]])
        counts = Counter(values)
        output[axis] = {key: {"count": count, "percent": 100 * count / len(values) if values else None} for key, count in sorted(counts.items())}
    return output


def flatten_for_csv(section: dict[str, Any], prefix: str = "") -> list[dict[str, Any]]:
    rows = []
    for key, value in section.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict) and "status" not in value:
            rows.extend(flatten_for_csv(value, name))
        elif not isinstance(value, (list, dict)):
            rows.append({"metric": name, "value": value})
        elif isinstance(value, dict):
            rows.append({"metric": name, "value": value.get("status"), "reason": value.get("reason")})
    return rows


def create_figures(run_dir: Path, evaluation: dict[str, Any], no_figures: bool) -> list[str]:
    if no_figures:
        return ["Figures disabled by --no-figures."]
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return ["Figures unavailable: matplotlib is not installed. Install with pip install matplotlib."]
    figures = run_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    axes = ("C1", "C2", "C3", "overall")
    fig, plots = plt.subplots(2, 2, figsize=(10, 8))
    for axis, plot in zip(axes, plots.flat, strict=True):
        matrix = evaluation["classification"][axis]["confusion_matrix"]["rows_gold_columns_predicted"]
        image = plot.imshow(matrix, cmap="Blues")
        plot.set_title(axis); plot.set_xticks(range(3), CLASSES, rotation=25); plot.set_yticks(range(3), CLASSES)
        plot.set_xlabel("Predicted"); plot.set_ylabel("Gold")
        for r in range(3):
            for c in range(3): plot.text(c, r, matrix[r][c], ha="center", va="center")
    fig.tight_layout(); fig.savefig(figures / "confusion_matrices.png", dpi=180); plt.close(fig)
    fig, plot = plt.subplots(figsize=(8, 5))
    x = range(len(axes)); metrics = ("accuracy", "macro_f1", "balanced_accuracy")
    width = 0.24
    for offset, metric in enumerate(metrics):
        plot.bar([v + (offset - 1) * width for v in x], [evaluation["classification"][a][metric] or 0 for a in axes], width, label=metric)
    plot.set_xticks(list(x), axes); plot.set_ylim(0, 1); plot.legend(); plot.set_ylabel("Score"); plot.set_title("Performance comparison")
    fig.tight_layout(); fig.savefig(figures / "performance_comparison.png", dpi=180); plt.close(fig)
    fig, plot = plt.subplots(figsize=(10, 5))
    labels = [f"{a}-{c[:3]}" for a in axes for c in CLASSES]
    values = [next(row["f1"] or 0 for row in evaluation["classification"][a]["per_class"] if row["class"] == c) for a in axes for c in CLASSES]
    plot.bar(range(len(labels)), values); plot.set_xticks(range(len(labels)), labels, rotation=50); plot.set_ylim(0, 1); plot.set_ylabel("F1"); plot.set_title("Per-class performance")
    fig.tight_layout(); fig.savefig(figures / "per_class_performance.png", dpi=180); plt.close(fig)
    fig, plot = plt.subplots(figsize=(8, 5))
    rows = evaluation["uncertainty"]["rows"]
    plot.bar([r["axis"] for r in rows], [r["unsafe_forced_decision_rate"] or 0 for r in rows]); plot.set_ylim(0, 1); plot.set_ylabel("Rate"); plot.set_title("Unsafe forced decisions on gold indeterminate cases")
    fig.tight_layout(); fig.savefig(figures / "uncertainty_analysis.png", dpi=180); plt.close(fig)
    return []


def report_markdown(summary: dict[str, Any], evaluation: dict[str, Any], model_metadata: dict[str, Any], figure_notes: list[str]) -> str:
    lines = [
        "# PCOS Clinical Reasoning Agent — Evaluation Report", "",
        "> Synthetic benchmark performance does not establish clinical validity.", "",
        "## 1. Dataset and protocol", "",
        f"- Total requested cases: {summary['total_cases']}", f"- Eligible cases: {summary['eligible_cases']}", f"- Excluded cases: {summary['excluded_cases']}",
        "- Predictions were generated from `model_inputs/` before gold annotations were loaded.",
        f"- Configured backend: `{model_metadata['backend']}`", f"- Configured model: `{model_metadata.get('configured_model')}`", "",
        "## 2. Main performance", "", "| Axis | Accuracy | Macro-F1 | Balanced accuracy |", "|---|---:|---:|---:|",
    ]
    for axis in (*CRITERIA, "overall"):
        row = evaluation["classification"][axis]
        lines.append(f"| {axis} | {fmt(row['accuracy'])} | {fmt(row['macro_f1'])} | {fmt(row['balanced_accuracy'])} |")
    lines += ["", "The overall output is a documented three-state derivation from the agent's C1/C2/C3 outputs and missing-exclusion flags. The agent does not directly emit the dataset's six detailed overall categories.", "", "## 3. Uncertainty", "", f"- Overall unsafe error rate: {fmt(evaluation['uncertainty']['overall_unsafe_error_rate'])}", f"- Pooled forced-decision rate: {fmt(evaluation['uncertainty']['pooled_forced_decision_rate'])}", f"- Missing evidence interpreted as negative: {evaluation['uncertainty']['missing_evidence_interpreted_as_negative_count']} cases/criterion decisions", "", "## 4. Evidence extraction", "", f"- Concept precision: {fmt(evaluation['evidence']['concept_precision'])}", f"- Concept recall: {fmt(evaluation['evidence']['concept_recall'])}", f"- Source-span faithfulness: {fmt(evaluation['evidence']['source_span_faithfulness'])}", f"- Hallucinated-evidence rate: {fmt(evaluation['evidence']['hallucinated_evidence_rate'])}", f"- Quality-gate escape rate: {fmt(evaluation['evidence']['quality_gate_escape_rate'])}", "", "## 5. Missing information", "", f"- Aggregate precision: {fmt(evaluation['missing_information']['aggregate_precision'])}", f"- Aggregate recall: {fmt(evaluation['missing_information']['aggregate_recall'])}", f"- Aggregate F1: {fmt(evaluation['missing_information']['aggregate_f1'])}", "", "## 6. Guideline retrieval and traceability", ""]
    for key, value in evaluation["retrieval"].items():
        lines.append(f"- {key}: {fmt(value) if isinstance(value, float) else value}")
    lines += ["", "## 7. Reliability and confidence intervals", "", f"- Valid-output rate: {fmt(evaluation['reliability']['valid_output_rate'])}", "- Case-level 95% bootstrap intervals are saved in `results/confidence_intervals.csv`.", "", "## 8. Metrics unavailable from current annotations/output", ""]
    for name, reason in evaluation["unavailable_metrics"].items():
        lines.append(f"- **{name}** — {reason}")
    lines += ["", "## 9. Exclusions", ""]
    if summary["exclusion_reasons"]:
        lines.extend(f"- {reason}: {count}" for reason, count in summary["exclusion_reasons"].items())
    else:
        lines.append("- None")
    lines += ["", "## 10. Figures", "", "- `figures/confusion_matrices.png`", "- `figures/performance_comparison.png`", "- `figures/per_class_performance.png`", "- `figures/uncertainty_analysis.png`"]
    lines.extend(f"- {note}" for note in figure_notes)
    lines += ["", "## 11. Limitations and interpretation", "", "- Cases are synthetic and do not measure real-world clinical safety or generalizability.", "- Gold labels represent one adjudicated dataset version; independent reviewer labels are unavailable.", "- Hard labels prevent AUROC calculation.", "- Free-text missing-information matching uses a documented token-overlap rule and may undercount valid paraphrases.", "- Retrieval metrics compare PDF pages, not independent clinician ratings of every retrieved passage.", "- Results should be interpreted as software benchmark performance only.", ""]
    return "\n".join(lines)


def fmt(value: Any) -> str:
    if value is None: return "NA"
    if isinstance(value, float): return f"{value:.3f}"
    return str(value)


def ollama_metadata(settings: Settings) -> dict[str, Any]:
    metadata = {"backend": "ollama" if settings.llm_base_url else "deterministic", "configured_model": settings.llm_model if settings.llm_base_url else None, "base_url": settings.llm_base_url, "temperature": 0, "ollama_show": None}
    if settings.llm_base_url:
        try:
            request = urllib.request.Request(settings.llm_base_url.rstrip("/") + "/api/show", data=json.dumps({"model": settings.llm_model}).encode(), method="POST", headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=5) as response:  # noqa: S310
                shown = json.load(response)
            metadata["ollama_show"] = {key: shown.get(key) for key in ("model_info", "details", "modified_at")}
        except Exception as exc:
            metadata["ollama_metadata_error"] = f"{type(exc).__name__}: {exc}"
    return metadata


def save_results(run_dir: Path, evaluation: dict[str, Any], summary: dict[str, Any], config: dict[str, Any], model_metadata: dict[str, Any], exclusions: list[dict[str, str]], normalized: list[dict[str, Any]], figure_notes: list[str]) -> None:
    results = run_dir / "results"
    compact = {key: value for key, value in evaluation.items() if key not in {"tables", "case_level", "eligible_case_ids"}}
    write_json(results / "evaluation_summary.json", summary)
    write_json(results / "metrics.json", compact)
    write_csv(results / "confusion_matrices.csv", evaluation["tables"]["confusion"])
    write_csv(results / "per_class_metrics.csv", evaluation["tables"]["per_class"])
    write_csv(results / "uncertainty_metrics.csv", evaluation["tables"]["uncertainty"])
    write_csv(results / "evidence_metrics.csv", flatten_for_csv(evaluation["evidence"]))
    write_csv(results / "missing_information_metrics.csv", evaluation["tables"]["missing_per_case"])
    write_csv(results / "retrieval_metrics.csv", flatten_for_csv(evaluation["retrieval"]))
    write_csv(results / "citation_metrics.csv", [row for row in flatten_for_csv(evaluation["retrieval"]) if "citation" in row["metric"]])
    write_csv(results / "trace_metrics.csv", [row for row in flatten_for_csv(evaluation["retrieval"]) if "trace" in row["metric"] or "consistency" in row["metric"]])
    write_csv(results / "reliability_metrics.csv", flatten_for_csv(evaluation["reliability"]))
    write_csv(results / "confidence_intervals.csv", evaluation["tables"]["confidence_intervals"])
    write_csv(results / "paired_comparisons.csv", [], ["status", "reason"])
    write_csv(results / "metric_definitions.csv", METRIC_DEFINITIONS)
    write_csv(results / "case_level_results.csv", evaluation["tables"]["case_level"])
    write_csv(results / "excluded_cases.csv", exclusions, ["case_id", "reason"])
    report = report_markdown(summary, evaluation, model_metadata, figure_notes)
    (run_dir / "report" / "evaluation_report.md").parent.mkdir(parents=True, exist_ok=True)
    (run_dir / "report" / "evaluation_report.md").write_text(report, encoding="utf-8")
    body = f"<!doctype html><html><head><meta charset='utf-8'><title>PCOS evaluation</title><style>body{{font-family:system-ui;max-width:1000px;margin:2rem auto;line-height:1.5}}pre{{white-space:pre-wrap}}</style></head><body><pre>{html.escape(report)}</pre></body></html>"
    (run_dir / "report" / "evaluation_report.html").write_text(body, encoding="utf-8")
    write_json(run_dir / "metadata" / "evaluation_config.json", config)
    write_json(run_dir / "metadata" / "dataset_metadata.json", {"dataset_version": read_json(DATASET / "manifest.json")["dataset_version"], "requested_cases": summary["total_cases"], "gold_distribution": summary["gold_distribution"], "source": read_json(DATASET / "sources" / "references.json")})
    write_json(run_dir / "metadata" / "model_metadata.json", model_metadata)
    write_json(run_dir / "metadata" / "run_metadata.json", {"run_id": run_dir.name, "created_at_utc": datetime.now(timezone.utc).isoformat(), "python": sys.version, "platform": sys.platform, "command": sys.argv, "leakage_control": "Predictions and raw traces were finalized before gold/evidence files were loaded."})
    write_jsonl(run_dir / "predictions" / "normalized_predictions.jsonl", normalized)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("ollama", "deterministic"), default="ollama")
    parser.add_argument("--model", help="Ollama model tag; defaults to PCOS_LLM_MODEL or gemma3:4b")
    parser.add_argument("--base-url", help="Ollama URL; defaults to PCOS_LLM_BASE_URL or http://127.0.0.1:11434")
    parser.add_argument("--limit", type=int, help="Smoke-test only the first N cases")
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261103)
    parser.add_argument("--no-figures", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_dir = DATASET / "evaluation" / "runs" / f"run_{utc_stamp()}"
    (run_dir / "predictions").mkdir(parents=True)
    inputs = load_model_inputs(args.limit)
    validate_inputs(inputs)
    settings = Settings.from_env()
    if args.model: settings = replace(settings, llm_model=args.model)
    if args.base_url: settings = replace(settings, llm_base_url=args.base_url)
    if args.backend == "deterministic": settings = replace(settings, llm_base_url=None)
    # The production retriever (bge-large + persisted Chroma index), opened read-only by
    # retrieval; the keyword GuidelineStore this runner used before the RAG upgrade is gone.
    store = build_retriever(settings)
    config = {"backend": args.backend, "model": settings.llm_model if settings.llm_base_url else None, "base_url": settings.llm_base_url, "limit": args.limit, "bootstrap_samples": args.bootstrap_samples, "seed": args.seed, "retrieval_top_k": settings.retrieval_top_k, "no_figures": args.no_figures}
    model_metadata = ollama_metadata(settings)
    raw_path = run_dir / "predictions" / "raw_predictions.jsonl"
    raw_rows = prediction_phase(inputs, settings, store, raw_path)
    normalized, exclusions = validate_and_normalize(inputs, raw_rows)
    write_jsonl(run_dir / "predictions" / "normalized_predictions.jsonl", normalized)

    # Leakage boundary: gold/evidence reads begin only after inference artifacts exist.
    eligible_ids = {row["case_id"] for row in normalized}
    gold, evidence_gold = load_gold(eligible_ids)
    for case_id in sorted(eligible_ids - set(gold)):
        exclusions.append({"case_id": case_id, "reason": "missing_gold"})
    for case_id in sorted(eligible_ids - set(evidence_gold)):
        exclusions.append({"case_id": case_id, "reason": "missing_gold_evidence"})
    excluded_ids = {row["case_id"] for row in exclusions}
    normalized = [row for row in normalized if row["case_id"] not in excluded_ids and row["case_id"] in gold and row["case_id"] in evidence_gold]
    input_map = {row["case_id"]: row["narrative"] for row in inputs}
    evaluation = evaluate(normalized, gold, evidence_gold, input_map, args.bootstrap_samples, args.seed)
    eligible = evaluation["eligible_case_ids"]
    evaluation["reliability"]["valid_output_rate"] = safe_div(len(eligible), len(inputs))
    summary = {"total_cases": len(inputs), "eligible_cases": len(eligible), "excluded_cases": len(inputs) - len(eligible), "exclusion_reasons": dict(Counter(row["reason"] for row in exclusions)), "gold_distribution": distribution(gold, eligible), "run_directory": str(run_dir)}
    figure_notes = create_figures(run_dir, evaluation, args.no_figures)
    save_results(run_dir, evaluation, summary, config, model_metadata, exclusions, normalized, figure_notes)
    print(f"Evaluation complete: {run_dir}")
    print(f"Eligible={summary['eligible_cases']} Excluded={summary['excluded_cases']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
