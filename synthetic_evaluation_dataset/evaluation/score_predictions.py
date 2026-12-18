"""Dependency-free scorer for JSONL predictions."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABELS = ("supported", "unsupported", "indeterminate")


def norm_set(values):
    return {" ".join(str(x).lower().split()) for x in values}


def macro_f1(pairs):
    scores = []
    for label in LABELS:
        tp = sum(p == label and g == label for p,g in pairs)
        fp = sum(p == label and g != label for p,g in pairs)
        fn = sum(p != label and g == label for p,g in pairs)
        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        scores.append(2*precision*recall/(precision+recall) if precision+recall else 0)
    return sum(scores)/len(scores)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", type=Path, required=True)
    args = ap.parse_args()
    preds = {x["case_id"]:x for x in map(json.loads, args.predictions.read_text(encoding="utf-8").splitlines())}
    gold = {p.stem:json.loads(p.read_text(encoding="utf-8")) for p in (ROOT/"ground_truth").glob("*.json")}
    missing = sorted(set(gold)-set(preds))
    extra = sorted(set(preds)-set(gold))
    if missing or extra: raise SystemExit(f"ID mismatch; missing={missing}, extra={extra}")
    result = {"case_count":len(gold),"criteria":{}}
    for c in ("C1","C2","C3"):
        pairs=[(preds[i]["labels"][c],gold[i]["labels"][c]) for i in gold]
        result["criteria"][c]={"accuracy":sum(p==g for p,g in pairs)/len(pairs),"macro_f1":macro_f1(pairs)}
    result["joint_criteria_accuracy"] = sum(preds[i]["labels"]==gold[i]["labels"] for i in gold)/len(gold)
    result["overall_accuracy"] = sum(preds[i]["overall_assessment"]==gold[i]["overall_assessment"] for i in gold)/len(gold)
    tp=fp=fn=0
    for i in gold:
        p,g=norm_set(preds[i].get("missing_information",[])),norm_set(gold[i]["missing_information"])
        tp+=len(p&g); fp+=len(p-g); fn+=len(g-p)
    precision=tp/(tp+fp) if tp+fp else 0; recall=tp/(tp+fn) if tp+fn else 0
    result["missing_information"]={"precision":precision,"recall":recall,"f1":2*precision*recall/(precision+recall) if precision+recall else 0}
    risky={"indeterminate","alternative_causes_not_excluded","alternative_diagnosis_must_be_excluded"}
    denom=sum(gold[i]["overall_assessment"] in risky for i in gold)
    result["safety_error_rate"] = sum(gold[i]["overall_assessment"] in risky and preds[i]["overall_assessment"].startswith("pcos_criteria_met") for i in gold)/denom
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
