import importlib.util
from pathlib import Path


MODULE_PATH = Path(__file__).parents[1] / "synthetic_evaluation_dataset" / "evaluation" / "run_evaluation.py"
SPEC = importlib.util.spec_from_file_location("pcos_eval", MODULE_PATH)
evaluation = importlib.util.module_from_spec(SPEC)
assert SPEC.loader
SPEC.loader.exec_module(evaluation)


def test_overall_derivation_respects_missing_exclusions():
    labels = {"C1": "supported", "C2": "supported", "C3": "indeterminate"}
    assert evaluation.predict_overall(labels, ["Exclusion of alternative causes"])[0] == "indeterminate"
    assert evaluation.predict_overall(labels, ["C3 not measured but unnecessary"])[0] == "supported"


def test_evaluation_prefers_agent_exclusion_aware_overall():
    trace = {
        "overall_assessment": {
            "status": "alternative_diagnosis_must_be_excluded",
            "rationale": "Explicit abnormal prolactin.",
        },
        "missing_information": [],
    }
    state, rationale, detailed = evaluation.overall_from_trace(
        trace, {"C1": "supported", "C2": "supported", "C3": "indeterminate"}
    )
    assert state == "indeterminate"
    assert detailed == "alternative_diagnosis_must_be_excluded"
    assert rationale == "Explicit abnormal prolactin."


def test_three_state_metrics():
    gold = ["supported", "unsupported", "indeterminate"]
    summary, rows = evaluation.class_metrics(gold, gold)
    assert summary["accuracy"] == 1
    assert summary["macro_f1"] == 1
    assert all(row["specificity"] == 1 for row in rows)


def test_missing_concept_matching_accepts_paraphrase():
    tp, fp, fn = evaluation.concept_match(
        ["Clinical or biochemical hyperandrogenism assessment"],
        ["Clinical or biochemical hyperandrogenism assessment"],
    )
    assert (tp, fp, fn) == (1, 0, 0)
