# Reproducibility and consistency audit

## Scope

This audit covers the manuscript deliverables and the latest completed evaluation run, `run_20261103_081810_099241`. It does not treat synthetic benchmark annotations as clinician-adjudicated labels and does not claim clinical validation.

## Verified items

- **PASS — Evaluation provenance:** latest completed run selected by timestamp.
- **PASS — Case accounting:** 60 requested, 60 eligible, zero excluded.
- **PASS — Model identity:** Ollama `gemma3:4b`; Gemma 3 architecture; 3,880,101,888 parameters (3.9B); GGUF Q4_K_M; llama.cpp runner; temperature 0.
- **PASS — Run configuration:** retrieval top-k 4, 1,000 bootstrap samples, seed 20261103.
- **PASS — Confusion matrices:** each matrix sums to 60 and row totals match stored gold supports.
- **PASS — Primary metrics:** reported accuracy, macro-F1, balanced accuracy, and class metrics match the stored counts.
- **PASS — Overall unsafe forced-decision denominator:** 0/36.
- **PASS — Pooled forced-decision denominator:** 14/119 = 0.117647.
- **PASS — Figure consistency:** all four latest-run plots were visually inspected against stored values; all manuscript pages were rendered and inspected.
- **PASS — Artifact structure:** final PDF has 37 pages; DOCX contains 17 tables and 10 embedded figures; exact requested title is present; no TODO/TBD/placeholder text was detected.
- **PASS — Baseline preservation:** manuscript construction did not execute the benchmark evaluator or modify stored predictions, metrics, plots, gold labels, or audit files.

## Warnings

- **WARNING — Reference standard:** annotations are project-created synthetic labels, not clinician adjudication.
- **WARNING — Overall output:** the reported three-state overall result is adapter-derived, not a direct Gemma output.
- **WARNING — Raw model payload:** parsed agent traces were stored, but the exact original Ollama HTTP response payload was not retained.
- **WARNING — C2 annotation policy:** four synthetic cases label C2 unsupported where only one C2 pathway is explicitly negative; the safer implementation returns indeterminate when the other pathway is unknown.
- **WARNING — Citation evaluation:** page mappings are synthetic benchmark annotations, not independent expert relevance judgments.

## Unavailable analyses

- AUROC and calibration: no probability or continuous score outputs.
- Paired statistical comparisons: no second-system predictions.
- Reviewer agreement and kappa: no independent reviewer label sets.
- Direct six-category overall performance: the agent does not emit the six detailed overall categories.
- Structured value, unit, and method exactness: corresponding adjudicated gold fields are absent.

## Disposition

The deliverables are internally consistent with the latest stored synthetic benchmark run and suitable as a research manuscript draft. They must not be presented as evidence of real-world diagnostic performance, clinical safety, or regulatory readiness.
