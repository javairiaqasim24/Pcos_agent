# PCOS polarity verification report

> **Update 2026-12-18.** The suite has been ported to the retrieval pipeline. It now runs `run_assessment` with the Chroma-backed `Retriever` over the synthetic test index, and its adversarial checks use a real-HTTP fake Ollama server. Before the port it ran against the removed keyword `GuidelineStore`, and the adversarial checks mocked `urlopen`. All 71 cases and expected statuses are unchanged, and all 71 pass after the port. The report below is the original 2026-11-03 run.

Date: 2026-11-03  
Scope: dedicated pre-benchmark verification only  
Command: `python -m pytest tests\polarity_verification\test_polarity_suite.py -vv`

## Outcome

**PASS — 71 passed, 0 failed (0.42 seconds).** One unrelated pytest/AnyIO deprecation warning was emitted. The 60-case benchmark was not run, and its stored gold labels, predictions, metrics, plots, and audit report were not written or regenerated.

The first verification pass exposed real gaps in C2 negative phrase extraction and in C2 OR-path adequacy handling. Those implementation defects were corrected before this final run. No polarity error escaped the final adversarial or tampering checks.

## Complete-pipeline polarity matrix

Every row exercised `run_assessment`, including extraction, criterion reasoning, deterministic correction, validators, overall assessment, and trace construction.

| Test | Expected | Actual | Result |
|---|---|---|---|
| C1 positive-only | SUPPORTED | SUPPORTED | PASS |
| C1 negative-only | UNSUPPORTED | UNSUPPORTED | PASS |
| C1 no evidence | INDETERMINATE | INDETERMINATE | PASS |
| C1 conflicting evidence | INDETERMINATE | INDETERMINATE | PASS |
| C1 inadequate “monthly periods” | INDETERMINATE | INDETERMINATE | PASS |
| C2 clinical positive-only | SUPPORTED | SUPPORTED | PASS |
| C2 biochemical positive-only | SUPPORTED | SUPPORTED | PASS |
| C2 both pathways negative | UNSUPPORTED | UNSUPPORTED | PASS |
| C2 no evidence | INDETERMINATE | INDETERMINATE | PASS |
| C2 same-pathway conflict | INDETERMINATE | INDETERMINATE | PASS |
| C2 inadequate mFG score 4 | INDETERMINATE | INDETERMINATE | PASS |
| C2 clinical positive + biochemical negative | SUPPORTED | SUPPORTED | PASS |
| C2 clinical negative + biochemical positive | SUPPORTED | SUPPORTED | PASS |
| C2 one negative pathway, other unknown | INDETERMINATE | INDETERMINATE | PASS |
| C3 positive-only | SUPPORTED | SUPPORTED | PASS |
| C3 negative-only | UNSUPPORTED | UNSUPPORTED | PASS |
| C3 no evidence | INDETERMINATE | INDETERMINATE | PASS |
| C3 conflicting evidence | INDETERMINATE | INDETERMINATE | PASS |
| C3 inadequate generic high AMH | INDETERMINATE | INDETERMINATE | PASS |

## Adversarial Gemma-response tests

The Ollama HTTP call was mocked so Gemma could deliberately return the wrong label. In every row, the final trace recorded `mode: ollama_corrected`, the original status, a correction reason, and the corrected status. All final validators passed.

| Adversarial response | Expected final | Actual final | Result |
|---|---|---|---|
| C1 negative-only → SUPPORTED | UNSUPPORTED | UNSUPPORTED | PASS |
| C2 negative-only → SUPPORTED | UNSUPPORTED | UNSUPPORTED | PASS |
| C3 negative-only → SUPPORTED | UNSUPPORTED | UNSUPPORTED | PASS |
| C1 positive-only → UNSUPPORTED | SUPPORTED | SUPPORTED | PASS |
| C2 positive-only → UNSUPPORTED | SUPPORTED | SUPPORTED | PASS |
| C3 positive-only → UNSUPPORTED | SUPPORTED | SUPPORTED | PASS |
| C1 conflict → SUPPORTED | INDETERMINATE | INDETERMINATE | PASS |
| C2 conflict → SUPPORTED | INDETERMINATE | INDETERMINATE | PASS |
| C3 conflict → SUPPORTED | INDETERMINATE | INDETERMINATE | PASS |
| C2 clinical positive + biochemical negative → UNSUPPORTED | SUPPORTED | SUPPORTED | PASS |

## Direct validator rejection tests

| Post-pipeline tampering | Expected | Actual | Result |
|---|---|---|---|
| C1 negative evidence changed to SUPPORTED | Reject | Rejected | PASS |
| C2 positive evidence changed to UNSUPPORTED | Reject | Rejected | PASS |
| C3 conflict changed to SUPPORTED | Reject | Rejected | PASS |

## Baseline-targeted regressions

The suite read, but did not write, the prior model inputs and synthetic gold files. These are cases with a synthetic gold label of UNSUPPORTED whose old stored prediction was SUPPORTED or INDETERMINATE and whose narrative contains adequate textual negative evidence. Expected and actual were UNSUPPORTED for every listed criterion/case pair.

| Criterion | Case IDs | Expected | Actual | Result |
|---|---|---|---|---|
| C1 | 003, 005, 007, 008, 010, 016, 021, 024, 025, 026, 027, 028, 029, 054, 055, 057 | UNSUPPORTED | UNSUPPORTED (all 16) | PASS |
| C2 | 002, 005, 006, 008, 021, 022, 023, 025, 027, 028, 053, 055, 056 | UNSUPPORTED | UNSUPPORTED (all 13) | PASS |
| C3 | 005, 006, 007, 009, 021, 022, 023, 025, 027 | UNSUPPORTED | UNSUPPORTED (all 9) | PASS |

The separate serialized-trace reachability test also passed: explicit negative evidence for C1, both C2 pathways, and C3 produced three final UNSUPPORTED statuses and `pcos_criteria_not_met` overall.

## Findings

- **UNSUPPORTED is genuinely reachable:** yes, both per criterion and in the serialized final output.
- **C2 OR logic is correct in the tested paths:** either adequate clinical or biochemical positive evidence yields SUPPORTED, even when the other pathway is negative. UNSUPPORTED requires adequate negative evidence for both pathways. A single negative pathway with the other unknown remains INDETERMINATE.
- **Polarity errors escaping validation:** none in this suite.
- **Auditability:** adversarial LLM corrections preserve the original label, correction reason, corrected label, execution mode, and validator outcome.

## Remaining weaknesses and boundaries

1. Text extraction is pattern-based. The suite covers known failures and representative adversarial wording, but cannot prove coverage of every clinical paraphrase.
2. Four C2 synthetic-gold cases—PCOS-SYN-026, PCOS-SYN-042, PCOS-SYN-046, and PCOS-SYN-057—label C2 UNSUPPORTED while their narratives explicitly negate only one C2 pathway and leave the other pathway unknown. They were intentionally not forced into the regression expectation: the implemented uncertainty policy returns INDETERMINATE. The immutable synthetic gold was not changed.
3. Gemma behavior was tested with deterministic mocked Ollama responses, not a live stochastic Gemma/Ollama invocation. This isolates validator behavior but does not characterize live model error frequency.
4. The verification does not establish clinical validity or clinician adjudication. It is a software verification against synthetic cases and the project's stated uncertainty policy.
5. Malformed transport responses, timeouts, and broad language robustness are separate concerns; this suite focuses on valid but adversarial labels and polarity consistency.

