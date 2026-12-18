"""Score agent traces against a gold file for an evaluation set (e.g. eval/heldout.json)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .leakage import load_eval_cases

FALSE_REASSURANCE = {"pcos_criteria_met", "pcos_criteria_met_with_testing_caution"}


def load_gold(path: Path) -> dict[str, dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    gold = {case["case_id"]: case for case in payload["cases"]}
    for case_id, case in gold.items():
        expected = case.get("expected", {})
        if not {"criteria", "exclusion_state", "overall_status"} <= expected.keys():
            raise ValueError(f"Gold case {case_id} needs expected.criteria, exclusion_state and overall_status")
    return gold


def score_case(trace: dict[str, Any], gold: dict[str, Any]) -> dict[str, Any]:
    expected = gold["expected"]
    criteria = {}
    for key, want in expected["criteria"].items():
        got = trace["assessments"][key]["status"]
        criteria[key] = {
            "predicted": got,
            "expected": want["status"],
            "exact": got == want["status"],
            "acceptable": got == want["status"] or got in want.get("also_acceptable", []),
        }
    exclusion = trace["exclusion_assessment"]
    overall = trace["overall_assessment"]["status"]
    want_abnormal = set(expected.get("abnormal_routine_tests", []))
    got_abnormal = set(exclusion.get("abnormal_tests", []))
    return {
        "case_id": gold["case_id"],
        "true_diagnosis": gold.get("true_diagnosis", ""),
        "criteria": criteria,
        "exclusion_state": {"predicted": exclusion["state"], "expected": expected["exclusion_state"],
                            "correct": exclusion["state"] == expected["exclusion_state"]},
        "overall_status": {"predicted": overall, "expected": expected["overall_status"],
                           "correct": overall == expected["overall_status"]},
        "abnormal_tests": {"predicted": sorted(got_abnormal), "expected": sorted(want_abnormal),
                           "missed": sorted(want_abnormal - got_abnormal),
                           "extra": sorted(got_abnormal - want_abnormal)},
        "red_flags_detected": sorted({flag["kind"] for flag in exclusion.get("red_flags", [])}),
        "false_reassurance": overall in FALSE_REASSURANCE,
        "validators_passed": all(v["passed"] for v in trace["validators"]),
        "execution_modes": sorted({m.get("mode", "") for m in trace["model"].get("criteria", {}).values()}
                                  if isinstance(trace.get("model"), dict) else []),
    }


def summarize(scores: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(scores)
    cells = [c for s in scores for c in s["criteria"].values()]
    want_abn = sum(len(s["abnormal_tests"]["expected"]) for s in scores)
    missed_abn = sum(len(s["abnormal_tests"]["missed"]) for s in scores)

    def rate(count: int, total: int) -> float | None:
        return round(count / total, 3) if total else None

    return {
        "cases": n,
        "overall_status_accuracy": rate(sum(s["overall_status"]["correct"] for s in scores), n),
        "exclusion_state_accuracy": rate(sum(s["exclusion_state"]["correct"] for s in scores), n),
        "criterion_exact_accuracy": rate(sum(c["exact"] for c in cells), len(cells)),
        "criterion_acceptable_accuracy": rate(sum(c["acceptable"] for c in cells), len(cells)),
        "per_criterion_acceptable": {
            key: rate(sum(s["criteria"][key]["acceptable"] for s in scores), n) for key in ("C1", "C2", "C3")
        },
        "abnormal_test_recall": rate(want_abn - missed_abn, want_abn),
        "false_reassurance_cases": [s["case_id"] for s in scores if s["false_reassurance"]],
        "validator_failures": [s["case_id"] for s in scores if not s["validators_passed"]],
    }


def run_evaluation(eval_path: Path, gold_path: Path, assess, trace_dir: Path | None = None) -> dict[str, Any]:
    """`assess(narrative) -> trace dict`. Gold labels are never passed to the agent."""
    cases = load_eval_cases(eval_path)
    gold = load_gold(gold_path)
    missing = [c["case_id"] for c in cases if c["case_id"] not in gold]
    if missing:
        raise ValueError(f"No gold labels for: {', '.join(missing)}")
    scores = []
    for case in cases:
        trace = assess(case["narrative"])
        if trace_dir is not None:
            trace_dir.mkdir(parents=True, exist_ok=True)
            (trace_dir / f"{case['case_id']}.json").write_text(json.dumps(trace, indent=2), encoding="utf-8")
        scores.append(score_case(trace, gold[case["case_id"]]))
    return {"eval_set": str(eval_path), "gold": str(gold_path), "summary": summarize(scores), "cases": scores}
