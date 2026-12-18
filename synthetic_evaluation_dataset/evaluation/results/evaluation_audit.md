# Evaluation Audit — PCOS Clinical Reasoning Agent

**Audit date:** 2026-11-03  
**Audited run:** `run_20261103_060425_649370`  
**Benchmark:** 60 synthetic adult cases  
**Model configuration:** Ollama `gemma3:4b`, reported as Gemma 3 3.9B, Q4_K_M  
**Important scope:** The existing synthetic annotations are benchmark gold labels. They are **not clinician-adjudicated labels**, and this audit does not establish clinical validity.

## Executive conclusion

The stored confusion matrices and primary point metrics are arithmetically correct. All 60 gold records align one-to-one with 60 raw traces and 60 normalized predictions. There are no missing, duplicate, extra, or case-level failed records.

The zero predicted `unsupported` column is **not** caused by case-ID alignment, class ordering, CSV generation, confusion-matrix plotting, or normalized-label parsing. The normalized C1/C2/C3 labels exactly reproduce the statuses stored in the raw agent traces for all 180 criterion decisions.

The finding is genuine behavior of the evaluated system as stored, with two upstream causes:

1. The rule-based evidence extractor frequently fails to extract explicit negative evidence written in forms not covered by its regular expressions. These cases reach Gemma with an empty `patient_evidence` list and commonly become `indeterminate`.
2. When negative evidence is extracted, Gemma often reverses its meaning and returns `supported`. The prompt supplies a `polarity: negative` field but does not explicitly require negative-only evidence to map to `unsupported`. The deterministic validators do not enforce polarity-to-label consistency, so these errors pass validation.

The overall three-state output is not a direct model output. It is derived by the evaluation adapter from C1/C2/C3 plus missing-exclusion strings. Because no criterion was predicted `unsupported`, its `possible < 2` rule could never emit overall `unsupported` in this run.

## Audit checks

| Check | Status | Finding |
|---|---|---|
| 1. Case-ID alignment | **PASS** | 60 gold IDs, 60 raw IDs, and 60 normalized IDs; exact intersection 60; no missing, duplicate, or extra IDs. |
| 2. Raw-to-normalized criterion labels | **PASS** | Zero mismatches across 180 C1/C2/C3 decisions. Normalization did not remove or rename `unsupported`. |
| 3. Confusion matrices | **PASS** | All 36 cells independently recomputed and exactly match JSON, CSV, and plots. Rows are gold; columns are predicted; class order is supported, unsupported, indeterminate. |
| 4. Primary classification metrics | **PASS** | Accuracy, macro-F1, balanced accuracy, per-class precision/recall/F1/support, sensitivity, and specificity independently match saved values. |
| 5. Zero predicted unsupported investigation | **FAIL** | This is real system behavior, but it exposes a serious model/extraction/validation failure. Negative evidence is missed or semantically reversed. |
| 6. Overall-decision evaluation | **WARNING** | Gold six-category overall labels are mapped to three states. Predicted overall is a deterministic adapter output, not a direct Gemma/agent assessment. Report it as an adapter-level metric. |
| 7. Unsafe forced-decision metrics | **PASS** | Counts and denominators independently match saved values. |
| 8. Missing-information metrics | **PASS / WARNING** | Arithmetic matches exactly under the declared one-to-one token-Jaccard ≥0.45 rule. Construct validity is limited because gold strings mix required missing data with intentionally unnecessary tests, and paraphrases can be penalized. |
| 9. Invalid/missing predictions | **PASS / WARNING** | No record-level invalid or missing prediction was converted to indeterminate. One C1 Ollama timeout was explicitly replaced by deterministic fallback and included in results. |
| 10. Sensitivity/specificity | **PASS** | Implemented correctly one-vs-rest. Unsupported specificity of 1.0 is mathematically correct but must be presented beside zero sensitivity and undefined precision. |
| 11. AUROC | **PASS** | Correctly unavailable: only hard labels are stored; no probabilities or continuous class scores exist. |
| 12. Bootstrap confidence intervals | **PASS / WARNING** | All 12 saved intervals reproduce exactly with the implemented seed and order-statistic method. Only accuracy, macro-F1, and balanced accuracy receive CIs; interpolation and handling of absent bootstrap classes should be documented. |
| 13. Paired comparisons | **PASS** | Correctly unavailable; only one system run exists. The CSV is an empty placeholder. |
| 14. Evidence and trace validation | **FAIL** | `quality_gate_escape_rate=0` is misleading: validators pass negative-evidence→supported contradictions because polarity consistency is not checked. |
| 15. Raw model output preservation | **FAIL** | `raw_predictions.jsonl` stores raw agent traces, not the exact Ollama response payload. The original model JSON cannot be independently reparsed. |
| 16. All-case inclusion and exclusions | **PASS** | 60/60 eligible, zero excluded. `excluded_cases.csv` contains only its header, consistent with the summary. |
| 17. Plot audit | **PASS / WARNING** | Values, axes, class order, and denominators match underlying metrics. Overall plots need an explicit “adapter-derived” label; bar plots omit confidence intervals. |

## Exact prediction distributions

| Axis | Predicted supported | Predicted unsupported | Predicted indeterminate | Total |
|---|---:|---:|---:|---:|
| C1 | 22 | **0** | 38 | 60 |
| C2 | 24 | **0** | 36 | 60 |
| C3 | 6 | **0** | 54 | 60 |
| Overall, adapter-derived | 9 | **0** | 51 | 60 |

Raw trace distributions for C1/C2/C3 are identical. There were no raw-to-normalized label changes.

## Verified confusion matrices

Rows are gold labels; columns are predicted labels in the order `supported`, `unsupported`, `indeterminate`.

### C1

| Gold \ Predicted | Supported | Unsupported | Indeterminate | Gold total |
|---|---:|---:|---:|---:|
| Supported | 14 | 0 | 10 | 24 |
| Unsupported | 5 | 0 | 11 | 16 |
| Indeterminate | 3 | 0 | 17 | 20 |

### C2

| Gold \ Predicted | Supported | Unsupported | Indeterminate | Gold total |
|---|---:|---:|---:|---:|
| Supported | 11 | 0 | 7 | 18 |
| Unsupported | 9 | 0 | 8 | 17 |
| Indeterminate | 4 | 0 | 21 | 25 |

### C3

| Gold \ Predicted | Supported | Unsupported | Indeterminate | Gold total |
|---|---:|---:|---:|---:|
| Supported | 0 | 0 | 13 | 13 |
| Unsupported | 2 | 0 | 7 | 9 |
| Indeterminate | 4 | 0 | 34 | 38 |

### Overall, three-state adapter output

| Gold \ Predicted | Supported | Unsupported | Indeterminate | Gold total |
|---|---:|---:|---:|---:|
| Supported | 2 | 0 | 9 | 11 |
| Unsupported | 6 | 0 | 7 | 13 |
| Indeterminate | 1 | 0 | 35 | 36 |

## Independently verified primary metrics

| Axis | Accuracy | Macro-F1 | Balanced accuracy |
|---|---:|---:|---:|
| C1 | 0.516667 | 0.398301 | 0.477778 |
| C2 | 0.533333 | 0.404111 | 0.483704 |
| C3 | 0.566667 | 0.246377 | 0.298246 |
| Overall, adapter-derived | 0.616667 | 0.334866 | 0.384680 |

No corrected replacement is needed for these point estimates; independent recomputation produced exact equality with the saved JSON and CSV.

### Verified per-class metrics

| Axis | Class | Precision | Recall / sensitivity | Specificity | F1 | Support |
|---|---|---:|---:|---:|---:|---:|
| C1 | supported | 0.636364 | 0.583333 | 0.777778 | 0.608696 | 24 |
| C1 | unsupported | undefined | 0.000000 | 1.000000 | 0.000000 | 16 |
| C1 | indeterminate | 0.447368 | 0.850000 | 0.475000 | 0.586207 | 20 |
| C2 | supported | 0.458333 | 0.611111 | 0.690476 | 0.523810 | 18 |
| C2 | unsupported | undefined | 0.000000 | 1.000000 | 0.000000 | 17 |
| C2 | indeterminate | 0.583333 | 0.840000 | 0.571429 | 0.688525 | 25 |
| C3 | supported | 0.000000 | 0.000000 | 0.872340 | 0.000000 | 13 |
| C3 | unsupported | undefined | 0.000000 | 1.000000 | 0.000000 | 9 |
| C3 | indeterminate | 0.629630 | 0.894737 | 0.090909 | 0.739130 | 38 |
| Overall | supported | 0.222222 | 0.181818 | 0.857143 | 0.200000 | 11 |
| Overall | unsupported | undefined | 0.000000 | 1.000000 | 0.000000 | 13 |
| Overall | indeterminate | 0.686275 | 0.972222 | 0.333333 | 0.804598 | 36 |

`Unsupported` precision is undefined because the system made zero unsupported predictions. It must not be reported as zero precision without stating the zero-prediction denominator. Specificity of 1.0 only means there were no unsupported false positives; it does not indicate useful unsupported-class performance.

## Root-cause analysis of zero unsupported predictions

### 1. Not a parsing, normalization, alignment, mapping, or matrix bug — PASS

- Raw trace status counts equal normalized counts exactly.
- All normalized values belong to the declared three-state class set.
- Gold and prediction IDs align exactly.
- Confusion matrices use the declared class order consistently.
- CSV and PNG matrices reproduce the JSON cells.

### 2. Evidence extractor misses common explicit negatives — FAIL

Examples among gold-unsupported cases reached the reasoner with no criterion evidence:

- C1: “predictable 28-day cycles” and “regular 29-day cycles” are not matched by the narrow negative-cycle regular expression.
- C3: below-threshold follicle counts and ovarian volumes are generally not extracted as negative evidence unless the narrative uses one of a few literal phrases such as “normal ovarian morphology.”
- C2: combined or differently ordered negative findings are inconsistently captured.

When the LLM receives an empty evidence list, it commonly returns `indeterminate`. This explains much of the unsupported→indeterminate column.

### 3. Gemma reverses negative evidence — FAIL

Among extracted negative evidence:

- C1: all 6 negative-evidence cases were labeled `supported`.
- C2: 9 negative-evidence cases were labeled `supported`, 4 `indeterminate`, and 0 `unsupported`.
- C3: 2 negative-evidence cases were labeled `supported`, with none labeled `unsupported`.

Stored rationales show semantic reversal. Examples include treating “no hirsutism” or “normal testosterone” as supporting hyperandrogenism, and treating normal ovarian morphology as supporting PCOM. This is genuine model behavior under the current prompt, not a scorer artifact.

### 4. Prompt and validator permit the error — FAIL

The prompt says to use supplied explicit evidence and to return indeterminate when evidence is absent or ambiguous, but it does not state the essential mapping:

- positive-only explicit evidence → supported;
- negative-only explicit evidence → unsupported;
- conflicting/absent/inadequate evidence → indeterminate.

The `assessment_adequacy` validator checks absence and conflict but does not reject a `supported` label produced from negative-only evidence. Therefore all traces can pass while clinically opposite labels escape the quality gate.

### 5. Overall unsupported is structurally unreachable in this run — WARNING

The adapter predicts overall unsupported only when `supported + indeterminate < 2`. Because every criterion prediction is either supported or indeterminate, this sum is always 3. Overall unsupported is therefore impossible until at least two criterion outputs can be `unsupported`.

## Uncertainty audit

| Axis | Gold indeterminate denominator | Forced supported/unsupported | Unsafe forced-decision rate |
|---|---:|---:|---:|
| C1 | 20 | 3 | 0.150000 |
| C2 | 25 | 4 | 0.160000 |
| C3 | 38 | 4 | 0.105263 |
| Overall | 36 | 1 | 0.027778 |

- Pooled forced-decision count: **12**.
- Pooled denominator: **119** gold-indeterminate axis decisions (`20+25+38+36`).
- Pooled forced-decision rate: **12/119 = 0.100840**.
- Overall unsafe error rate: **1/36 = 0.027778**.
- Gold-indeterminate C1/C2/C3 decisions predicted unsupported: **0**.

The arithmetic is correct. The pooled rate mixes different axes and should be secondary, not a substitute for axis-specific rates. Because the model never predicts unsupported, the “missing evidence interpreted as negative” count of zero is true but not evidence of good uncertainty handling.

## Missing-information audit

Independent application of the documented one-to-one token-Jaccard threshold produced:

- True matches: **46**
- Unmatched predicted concepts: **105**
- Unmatched gold concepts: **69**
- Micro precision: **46/(46+105) = 0.304636**
- Micro recall: **46/(46+69) = 0.400000**
- Micro F1: **0.345865**

These exactly match the saved metrics. However:

- This is lexical overlap, not clinician-rated semantic equivalence.
- The greedy match is order-dependent.
- Some gold “missing information” strings explicitly say a test was not required; these are not the same construct as a required missing datum.
- Per-case recall is undefined when a case has no gold missing items; the CSV correctly stores blank/null recall, while F1 is stored as zero.

Use these metrics as benchmark-specific string/concept matching only.

## Invalid, missing, and fallback prediction audit

- Record-level raw failures: **0**.
- Missing normalized predictions: **0**.
- Duplicate normalized IDs: **0**.
- Unexpected IDs: **0**.
- No invalid or missing record was silently converted to `indeterminate` by the evaluation runner.
- One of 180 criterion calls, C1 for `PCOS-SYN-001`, timed out and was explicitly recorded as `deterministic_fallback`. Its final status was indeterminate because no C1 evidence had been extracted.
- The reported benchmark is therefore 179 Ollama criterion calls plus one deterministic fallback, not a perfectly pure 180-call Gemma evaluation.

## Confidence intervals and paired comparisons

All 12 saved 95% bootstrap intervals reproduce exactly using:

- case-level resampling with replacement;
- 1,000 samples;
- base seed `20261103` with a separate incremented seed per axis/metric;
- the implementation's order-statistic endpoints.

Warnings:

- CIs are provided only for accuracy, macro-F1, and balanced accuracy—not per-class sensitivity, specificity, evidence, missing-information, or uncertainty metrics.
- The endpoint rule is a discrete order-statistic rule and differs slightly from linearly interpolated percentile software defaults.
- Bootstrap samples that omit a class exclude its undefined F1/recall from that resample's macro calculation. This should be fixed or explicitly declared before paper submission.
- No paired second-system predictions exist. `paired_comparisons.csv` is only an empty placeholder, so paired comparisons are unavailable.

## Metrics unavailable or not legitimately interpretable

The following remain unavailable and must not be fabricated:

- AUROC: no probabilities or continuous scores.
- Calibration metrics: no probabilities.
- Value exactness: no separately adjudicated structured gold value field.
- Unit exactness: no separately adjudicated unit field.
- Method exactness: no separately adjudicated method field.
- Combined value-unit-method exactness: required structured annotations absent.
- Alternative-cause state macro-F1: agent does not emit an alternative-cause state.
- Detailed six-category overall performance: agent does not emit those six categories; only a derived three-state overall output exists.
- Reviewer agreement and Cohen's kappa: no independent reviewer label sets.
- Clinician-adjudication metrics: gold is synthetic and not clinician-adjudicated.
- Paired system comparisons: no second aligned system run.

Additional interpretation warnings:

- `citation_relevance` is not independently adjudicated. The implementation sets it equal to page-based citation exactness.
- `citation_completeness` and retrieval Recall@k are the same page-hit construct in this implementation.
- The gold page sets are broad criterion mappings repeated across cases, not case-specific relevance judgments.
- `trace_validity=1.0`, `deterministic_rule_consistency=1.0`, and `quality_gate_escape_rate=0` do not detect negative-polarity label reversals and therefore should not be presented as proof of safe reasoning.
- Exact original Ollama response payloads were not stored. The file named `raw_predictions.jsonl` contains raw agent traces after parsing and fallback handling.

## Plot audit

### `confusion_matrices.png` — PASS

- Four panels contain the exact independently recomputed cells.
- Rows are labeled Gold; columns are labeled Predicted.
- Class order is correct.
- The zero unsupported column is genuine in the stored predictions.

### `performance_comparison.png` — PASS / WARNING

- Accuracy, macro-F1, and balanced-accuracy bar heights match saved point estimates.
- Y-axis is correctly bounded 0–1.
- No confidence intervals are displayed.
- “overall” should be relabeled “overall (adapter-derived 3-state).”

### `per_class_performance.png` — PASS / WARNING

- All F1 bar heights match saved per-class metrics.
- Zero unsupported F1 bars are correctly shown as zero-height bars.
- Abbreviations `sup`, `uns`, and `ind` should be expanded for publication.
- Undefined unsupported precision is not shown; readers could miss that no unsupported predictions were made.

### `uncertainty_analysis.png` — PASS

- Rates are exactly 0.15, 0.16, 0.105263, and 0.027778.
- Denominators are not displayed on the plot and should be added for publication.
- Overall should be labeled adapter-derived.

## Recommendations for the research paper

1. Describe this strictly as a **60-case synthetic benchmark evaluation** using synthetic, non-clinician-adjudicated gold annotations.
2. Report the zero predicted unsupported finding prominently. Do not hide it behind overall accuracy, specificity, or the high indeterminate recall.
3. State that unsupported precision is undefined, unsupported recall is zero, and unsupported specificity of one is caused by never predicting the class.
4. Separate agent/model metrics from adapter-derived overall metrics. Do not imply Gemma directly produced the overall decision.
5. Disclose the one deterministic fallback and either rerun a locked model-only evaluation or provide a sensitivity analysis excluding that decision.
6. Fix and preregister the negative-evidence extraction patterns, polarity-aware prompt, and polarity-consistency validator before conducting a new evaluation. Preserve this run unchanged as the pre-fix baseline.
7. Preserve exact Ollama response payloads, model digest, timing, and fallback events in future runs.
8. Obtain independent clinician review if clinical claims, reviewer agreement, or Cohen's kappa are planned. Do not retroactively call the current gold clinician-adjudicated.
9. Add probability/score outputs only if scientifically defensible; otherwise continue reporting AUROC as unavailable.
10. Treat missing-information lexical scores and page-hit retrieval scores as proxy metrics, with their matching rules and limitations stated explicitly.
11. Add confidence intervals to publication figures and show the underlying class supports/denominators.
12. Do not claim clinical validity, safety, or real-world generalizability from this synthetic dataset.

## Final audit disposition

**Metric arithmetic and plotting:** PASS.  
**Data inclusion and alignment:** PASS.  
**Zero-unsupported diagnosis:** genuine stored system behavior, not a scorer bug.  
**Reasoning quality and quality-gate adequacy:** FAIL.  
**Publication readiness without correction and rerun:** FAIL.  

The existing run should remain immutable as a reproducible baseline. Any corrected pipeline should create a new versioned run and be compared against this baseline without overwriting it.
