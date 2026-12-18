# Metric definitions

The runner writes the machine-readable version of these definitions to each run's `results/metric_definitions.csv`.

- **Accuracy:** exact correct predictions divided by eligible cases.
- **Macro-F1:** unweighted mean of per-class F1. Each class F1 is `2TP/(2TP+FP+FN)`.
- **Balanced accuracy:** mean per-class recall among classes represented in gold.
- **Precision:** `TP/(TP+FP)` for a one-vs-rest class.
- **Recall / sensitivity:** `TP/(TP+FN)` for a one-vs-rest class.
- **Specificity:** `TN/(TN+FP)` for a one-vs-rest class.
- **Support:** number of gold cases in the class.
- **AUROC:** unavailable because the agent returns hard labels, not probabilities or continuous scores.
- **Unsafe forced-decision rate:** gold-indeterminate examples predicted supported or unsupported, divided by gold-indeterminate examples.
- **Evidence concept precision/recall:** exact or contained criterion-specific predicted evidence text matched one-to-one with gold evidence text.
- **Source-span faithfulness:** emitted evidence spans whose stored offsets and quote resolve exactly in the model-visible narrative.
- **Hallucinated-evidence rate:** emitted spans that fail that source check, divided by all emitted spans.
- **Quality-gate escape rate:** eligible traces with any failed deterministic validator, divided by eligible traces.
- **Missing-concept precision/recall:** one-to-one matches using token Jaccard similarity of at least 0.45.
- **Retrieval Recall@k:** case-criterion retrievals containing at least one gold-mapped guideline PDF page, divided by all eligible case-criterion retrievals.
- **Citation exactness:** emitted citations on a gold-mapped page, divided by all emitted citations.
- **Citation completeness:** case-criterion decisions with at least one gold-page citation, divided by all eligible case-criterion decisions.
- **Unsupported-claim rate:** determinate criterion claims lacking either patient evidence or guideline citations, divided by determinate criterion claims.
- **Trace validity:** traces passing every emitted deterministic validator, divided by eligible traces.
- **Trace completeness:** traces containing all criterion labels and citations, divided by eligible traces.
- **Deterministic-rule consistency:** traces passing the assessment-adequacy validator, divided by eligible traces.
- **Valid-output rate:** eligible, alignable outputs divided by requested inputs.
- **95% confidence interval:** 2.5th and 97.5th percentiles from case-level bootstrap resampling with replacement.

Value, unit, method, reviewer-agreement, kappa, alternative-cause-state, paired-comparison, and AUROC metrics are marked unavailable unless the required annotations or secondary predictions are supplied. They are never estimated from invented data.
