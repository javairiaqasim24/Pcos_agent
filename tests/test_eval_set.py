import json
import re
from pathlib import Path

import pytest

from pcos_agent.evaluation import load_gold, run_evaluation, score_case
from pcos_agent.leakage import load_eval_cases
from pcos_agent.pipeline import run_assessment

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "eval" / "heldout.json"
GOLD = ROOT / "eval" / "heldout_gold.json"
STATUSES = {"supported", "unsupported", "indeterminate"}

# Final diagnoses must never appear in the narrative given to the agent.
DIAGNOSIS_TERMS = (
    r"sertoli", r"leydig", r"androgen[- ]secreting", r"prolactinoma", r"adenoma", r"hypothyroid",
    r"cushing", r"adrenal hyperplasia", r"\bCAH\b", r"HSD3B2", r"3[- ]?beta", r"athlete triad", r"RED-S",
    r"hypothalamic amenorrh", r"ovarian insufficiency", r"\bPOI\b", r"ovarian failure",
    r"insulin resistance syndrome", r"\bINSR\b", r"hyperstimulation",
)


def test_eval_set_and_gold_are_consistent():
    cases = load_eval_cases(EVAL)
    gold = load_gold(GOLD)
    assert len(cases) == 8
    assert {c["case_id"] for c in cases} == set(gold)
    for case in cases:
        g = gold[case["case_id"]]
        assert g["source_document_id"] == case["source_document_id"]
        for key in ("C1", "C2", "C3"):
            want = g["expected"]["criteria"][key]
            assert want["status"] in STATUSES and set(want["also_acceptable"]) <= STATUSES


def test_narratives_do_not_reveal_the_diagnosis():
    for case in load_eval_cases(EVAL):
        for term in DIAGNOSIS_TERMS:
            assert not re.search(term, case["narrative"], re.I), (case["case_id"], term)


def test_eval_sources_are_heldout_in_manifest():
    manifest = json.loads((ROOT / "sources" / "manifest.json").read_text(encoding="utf-8"))
    split = {e["document_id"]: e["split"] for e in manifest["entries"]}
    for case in load_eval_cases(EVAL):
        assert split.get(case["source_document_id"]) == "heldout_eval"


def test_evaluation_runs_end_to_end(retriever, test_settings, tmp_path):
    report = run_evaluation(
        EVAL, GOLD, lambda text: run_assessment(text, retriever, test_settings).to_dict(), tmp_path / "traces",
    )
    assert report["summary"]["cases"] == 8
    assert report["summary"]["validator_failures"] == []
    assert len(list((tmp_path / "traces").glob("HO-*.json"))) == 8


def test_false_reassurance_is_flagged():
    gold = load_gold(GOLD)["HO-07"]
    trace = {
        "assessments": {k: {"status": "supported"} for k in ("C1", "C2", "C3")},
        "exclusion_assessment": {"state": "adequate", "abnormal_tests": [], "red_flags": []},
        "overall_assessment": {"status": "pcos_criteria_met"},
        "validators": [{"passed": True}],
        "model": {"criteria": {}},
    }
    score = score_case(trace, gold)
    assert score["false_reassurance"] and not score["overall_status"]["correct"]
    assert score["abnormal_tests"]["missed"] == ["FSH", "TSH"]


@pytest.mark.parametrize("bad", [{"cases": [{"case_id": "x"}]}])
def test_gold_requires_expected_fields(tmp_path, bad):
    path = tmp_path / "gold.json"
    path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises((ValueError, KeyError)):
        load_gold(path)
