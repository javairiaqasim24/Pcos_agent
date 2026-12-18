# Synthetic PCOS Clinical Reasoning Evaluation Dataset

This package contains 60 fictional adult cases for testing a PCOS reasoning system. No person or medical record was used. The cases are based primarily on the 2023 International Evidence-Based PCOS Guideline.

## The three criteria in plain English

- **C1 — ovulatory dysfunction:** the ovaries do not release eggs regularly. In adults this often appears as cycles longer than 35 days, fewer than eight cycles per year, or confirmed anovulation even with regular bleeding.
- **C2 — hyperandrogenism:** excess androgen effect. It may be clinical, especially hirsutism (coarse terminal hair in androgen-sensitive areas), or biochemical, shown by reliable androgen tests.
- **C3 — PCOM:** polycystic ovarian morphology. In adults this can be defined by standardized ultrasound or an assay-specific AMH cutoff. AMH is not a stand-alone PCOS diagnosis.

Adult PCOS generally uses a two-of-three framework **after other causes are excluded**. If C1 and C2 are already established, ultrasound or AMH is not required. Missing data is labeled `indeterminate`, never silently treated as normal.

## Leakage-safe layout

- `model_inputs/`: the only folder an evaluated model should see; contains case IDs and narratives, with no labels.
- `ground_truth/`: hidden gold labels, overall assessment, missing information, rationale, category, and difficulty.
- `evidence/`: exact narrative character spans and guideline mappings.
- `cases/`: human-readable review sheets combining narrative and answer key. Never provide these to the model.
- `sources/`: full source record, checksum, and recommendation-to-page map.
- `validation/`: dataset validator and generated quality-control reports.
- `evaluation/`: prediction format, metrics, protocol, and remote-GPU instructions.
- `tools/`: deterministic dataset builder.

## Rebuild and validate

From this dataset directory:

```powershell
python tools/build_dataset.py
python validation/validate_dataset.py
python evaluation/score_predictions.py --predictions predictions.jsonl
```

For the complete agent-to-report workflow, run from the project root:

```powershell
python synthetic_evaluation_dataset/evaluation/run_evaluation.py --backend deterministic --limit 3 --bootstrap-samples 100
python synthetic_evaluation_dataset/evaluation/run_evaluation.py --backend ollama --model gemma3:4b
```

Each invocation creates a new directory under `evaluation/runs/` and never overwrites an older run.

For step-by-step Windows instructions, see [`evaluation/RUN_ON_WINDOWS.md`](evaluation/RUN_ON_WINDOWS.md). Metric numerator, denominator, and applicability definitions are in [`evaluation/METRICS.md`](evaluation/METRICS.md).

## Important limitation

This is a synthetic benchmark for software evaluation, not a clinical dataset and not a substitute for professional diagnosis. Its labels are intentionally scoped to the information stated in each narrative.
