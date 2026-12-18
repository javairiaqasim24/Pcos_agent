# PCOS Clinical Reasoning Agent — Evaluation Report

> Synthetic benchmark performance does not establish clinical validity.

## 1. Dataset and protocol

- Total requested cases: 1
- Eligible cases: 1
- Excluded cases: 0
- Predictions were generated from `model_inputs/` before gold annotations were loaded.
- Configured backend: `deterministic`
- Configured model: `None`

## 2. Main performance

| Axis | Accuracy | Macro-F1 | Balanced accuracy |
|---|---:|---:|---:|
| C1 | 0.000 | 0.000 | 0.000 |
| C2 | 1.000 | 1.000 | 1.000 |
| C3 | 1.000 | 1.000 | 1.000 |
| overall | 0.000 | 0.000 | 0.000 |

The overall output is a documented three-state derivation from the agent's C1/C2/C3 outputs and missing-exclusion flags. The agent does not directly emit the dataset's six detailed overall categories.

## 3. Uncertainty

- Overall unsafe error rate: NA
- Pooled forced-decision rate: 0.000
- Missing evidence interpreted as negative: 0 cases/criterion decisions

## 4. Evidence extraction

- Concept precision: 1.000
- Concept recall: 0.500
- Source-span faithfulness: 1.000
- Hallucinated-evidence rate: 0.000
- Quality-gate escape rate: 0.000

## 5. Missing information

- Aggregate precision: 0.000
- Aggregate recall: 0.000
- Aggregate F1: 0.000

## 6. Guideline retrieval and traceability

- recall_at_k: 0.667
- k: 4
- citation_exactness: 0.250
- citation_relevance: 0.250
- citation_completeness: 0.667
- unsupported_claim_rate: 0.000
- trace_validity: 1.000
- trace_completeness: 1.000
- deterministic_rule_consistency: 1.000

## 7. Reliability and confidence intervals

- Valid-output rate: 1.000
- Case-level 95% bootstrap intervals are saved in `results/confidence_intervals.csv`.

## 8. Metrics unavailable from current annotations/output

- **value_exactness** — Gold evidence has free-text spans but no separately adjudicated value field.
- **unit_exactness** — Gold evidence has no separately adjudicated unit field.
- **method_exactness** — Gold evidence has no separately adjudicated method field.
- **combined_value_unit_method_exactness** — Required structured value/unit/method gold annotations are unavailable.
- **alternative_cause_state_macro_f1** — The agent does not emit an alternative-cause state prediction.
- **reviewer_agreement** — The dataset contains one adjudicated gold label set and no independent reviewer labels.
- **cohens_kappa** — At least two independent reviewer label sets are required.
- **paired_system_comparisons** — This run evaluates one system; no paired second-system predictions were supplied.
- **auroc** — No probabilities or continuous decision scores are emitted.
- **detailed_overall_6class_performance** — The agent emits criterion states only; the evaluation adapter derives a transparent three-state overall output and does not invent six-class alternative-cause predictions.

## 9. Exclusions

- None

## 10. Figures

- `figures/confusion_matrices.png`
- `figures/performance_comparison.png`
- `figures/per_class_performance.png`
- `figures/uncertainty_analysis.png`
- Figures disabled by --no-figures.

## 11. Limitations and interpretation

- Cases are synthetic and do not measure real-world clinical safety or generalizability.
- Gold labels represent one adjudicated dataset version; independent reviewer labels are unavailable.
- Hard labels prevent AUROC calculation.
- Free-text missing-information matching uses a documented token-overlap rule and may undercount valid paraphrases.
- Retrieval metrics compare PDF pages, not independent clinician ratings of every retrieved passage.
- Results should be interpreted as software benchmark performance only.
