"""Automated structural, leakage, label, and traceability validation."""
from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABELS = {"supported", "unsupported", "indeterminate"}
OVERALL = {"pcos_criteria_met", "pcos_criteria_met_with_testing_caution", "pcos_criteria_not_met", "indeterminate", "alternative_causes_not_excluded", "alternative_diagnosis_must_be_excluded"}


def validate():
    errors, warnings = [], []
    inputs = [json.loads(line) for line in (ROOT / "model_inputs" / "cases.jsonl").read_text(encoding="utf-8").splitlines() if line]
    ids = [x.get("case_id") for x in inputs]
    if len(inputs) != 60: errors.append(f"Expected 60 model inputs, found {len(inputs)}")
    if len(set(ids)) != len(ids): errors.append("Duplicate case IDs")
    forbidden = {"labels","overall_assessment","missing_information","rationale","ground_truth","difficulty","category"}
    for row in inputs:
        leak = forbidden & set(row)
        if leak: errors.append(f"{row.get('case_id')}: leaked model-input keys {sorted(leak)}")
        if set(row) != {"case_id","narrative"}: errors.append(f"{row.get('case_id')}: model input has unexpected keys")
    refs = json.loads((ROOT / "sources" / "references.json").read_text(encoding="utf-8"))
    source_ids = {s["source_id"] for s in refs["sources"]}
    label_counts = {c: Counter() for c in ("C1","C2","C3")}
    for row in inputs:
        cid, narrative = row["case_id"], row["narrative"]
        gp, ep = ROOT / "ground_truth" / f"{cid}.json", ROOT / "evidence" / f"{cid}.json"
        cp, tp = ROOT / "cases" / f"{cid}.md", ROOT / "model_inputs" / f"{cid}.txt"
        for p in (gp,ep,cp,tp):
            if not p.exists(): errors.append(f"{cid}: missing {p.relative_to(ROOT)}")
        if not gp.exists() or not ep.exists(): continue
        gold, ev = json.loads(gp.read_text(encoding="utf-8")), json.loads(ep.read_text(encoding="utf-8"))
        if gold["case_id"] != cid or ev["case_id"] != cid: errors.append(f"{cid}: cross-file ID mismatch")
        if gold["population"]["life_stage"] != "adult" or gold["population"]["age_years"] < 18: errors.append(f"{cid}: population is not adult")
        if set(gold["labels"]) != {"C1","C2","C3"}: errors.append(f"{cid}: criterion keys invalid")
        for c,label in gold["labels"].items():
            label_counts[c][label] += 1
            if label not in LABELS: errors.append(f"{cid}: invalid {c} label {label}")
        if gold["overall_assessment"] not in OVERALL: errors.append(f"{cid}: invalid overall assessment")
        if not gold["relevant_clinical_observations"]: errors.append(f"{cid}: relevant clinical observations are empty")
        supported = sum(v == "supported" for v in gold["labels"].values())
        indeterminate = sum(v == "indeterminate" for v in gold["labels"].values())
        if gold["overall_assessment"].startswith("pcos_criteria_met") and supported < 2: errors.append(f"{cid}: met outcome has fewer than two supported criteria")
        if gold["overall_assessment"] == "pcos_criteria_not_met" and (supported >= 2 or indeterminate): errors.append(f"{cid}: not-met outcome is logically inconsistent")
        for span in ev["spans"]:
            if narrative[span["start"]:span["end"]] != span["text"]: errors.append(f"{cid}: bad evidence offset for {span['criterion']}")
            if span["criterion"] not in {"C1","C2","C3"}: errors.append(f"{cid}: bad span criterion")
            if span["supports_label"] != gold["labels"][span["criterion"]]: errors.append(f"{cid}: span label mismatch")
        if set(ev.get("criterion_evidence", {})) != {"C1","C2","C3"}: errors.append(f"{cid}: criterion evidence keys invalid")
        for criterion, item in ev.get("criterion_evidence", {}).items():
            if item["gold_label"] != gold["labels"][criterion]: errors.append(f"{cid}: criterion evidence label mismatch for {criterion}")
            if not item["basis"]: errors.append(f"{cid}: criterion evidence basis missing for {criterion}")
            if gold["labels"][criterion] != "indeterminate" and not item["span_indexes"]: errors.append(f"{cid}: determinate {criterion} has no evidence span")
            if any(i < 0 or i >= len(ev["spans"]) or ev["spans"][i]["criterion"] != criterion for i in item["span_indexes"]): errors.append(f"{cid}: bad span index for {criterion}")
        for criterion,mappings in ev["guideline_mapping"].items():
            if not mappings: errors.append(f"{cid}: empty guideline mapping for {criterion}")
            for ref in mappings:
                if ref["source_id"] not in source_ids: errors.append(f"{cid}: unknown source")
                if not isinstance(ref["pdf_page"], int) or ref["pdf_page"] < 1: errors.append(f"{cid}: invalid PDF page")
                if not ref["recommendation"]: errors.append(f"{cid}: missing recommendation")
    for c,counts in label_counts.items():
        if set(counts) != LABELS: warnings.append(f"{c}: not all labels represented")
    report = {"generated_at": datetime.now(timezone.utc).isoformat(), "status": "PASS" if not errors else "FAIL", "checks": {"case_count": len(inputs), "unique_ids": len(set(ids)), "adult_cases": sum(json.loads((ROOT/'ground_truth'/f"{cid}.json").read_text())["population"]["age_years"] >= 18 for cid in ids), "model_input_allowed_fields_only": not any(forbidden & set(r) for r in inputs), "label_counts": {c: dict(v) for c,v in label_counts.items()}}, "errors": errors, "warnings": warnings}
    (ROOT / "validation" / "validation_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(validate())
