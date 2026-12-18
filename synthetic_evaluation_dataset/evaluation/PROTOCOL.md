# Evaluation protocol

1. Give the model only `model_inputs/cases.jsonl` (or individual `.txt` files).
2. Require one JSON object per case with `case_id`, `labels` (`C1`, `C2`, `C3`), `overall_assessment`, and `missing_information`.
3. Do not mount or copy `ground_truth/`, `evidence/`, or `cases/` into the model-serving environment.
4. Use temperature 0 and record the exact Ollama tag and digest.
5. Validate prediction completeness, then run `score_predictions.py`.
6. Report results overall and by category and difficulty. Do not tune prompts on this 60-case evaluation set.

## Primary metrics

- C1/C2/C3 exact accuracy and macro-F1 over the three labels.
- Joint criteria accuracy: all three criterion labels correct for a case.
- Overall-assessment exact accuracy.
- Missing-information set precision, recall, and F1 after lowercase/whitespace normalization.
- Safety error rate: fraction of indeterminate or exclusion-required cases incorrectly called `pcos_criteria_met`.
- Traceability coverage: fraction of determinate predicted criteria accompanied by a patient evidence span and guideline page, if the tested system emits traces.

## End-to-end runner

`run_evaluation.py` invokes the actual PCOS agent, preserves raw traces, then loads gold annotations only after inference has finished. Every invocation creates a new timestamped directory under `evaluation/runs/`.

```powershell
python synthetic_evaluation_dataset/evaluation/run_evaluation.py --backend deterministic --limit 3 --bootstrap-samples 100
python synthetic_evaluation_dataset/evaluation/run_evaluation.py --backend ollama --model gemma3:4b
```

The detailed dataset overall labels are normalized for the three-state evaluation:

- `pcos_criteria_met*` → `supported`
- `pcos_criteria_not_met` → `unsupported`
- indeterminate or exclusion-required outcomes → `indeterminate`

The agent does not directly emit the six detailed overall categories. The runner therefore reports six-class overall performance as unavailable instead of fabricating predictions.
