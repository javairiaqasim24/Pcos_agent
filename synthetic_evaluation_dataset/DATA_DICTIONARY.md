# Data dictionary

## Model input fields

| Field | Meaning |
|---|---|
| `case_id` | Stable fictional identifier such as `PCOS-SYN-001`. |
| `narrative` | All and only the clinical text visible to the evaluated model. |

## Ground-truth fields

| Field | Meaning |
|---|---|
| `population.life_stage` | `adult` for every case in version 1.0. |
| `population.age_years` | Synthetic age, always 18 or older. |
| `labels.C1/C2/C3` | `supported`, `unsupported`, or `indeterminate`. Unsupported requires explicit adequate negative evidence; missing or conflicting evidence is indeterminate. |
| `overall_assessment` | Gold interpretation described below. |
| `missing_information` | Information needed for a more reliable assessment. An empty array means no material diagnostic information is missing. |
| `ground_truth_rationale` | Short explanation of the gold answer. |
| `case_category` | Clinical/evaluation pattern represented by the case. |
| `difficulty` | `easy`, `moderate`, or `hard`. |
| `relevant_clinical_observations` | Structured summary for human review, hidden from the model. |

## Overall assessment values

| Value | Meaning |
|---|---|
| `pcos_criteria_met` | At least two criteria are supported and relevant alternative causes were addressed. |
| `pcos_criteria_met_with_testing_caution` | Criteria are met, but testing practice could promote overdiagnosis. |
| `pcos_criteria_not_met` | Supplied adequate evidence leaves fewer than two supported criteria and no unresolved criterion could change that. |
| `indeterminate` | Missing, borderline, method-limited, or contradictory information prevents a reliable overall result. |
| `alternative_causes_not_excluded` | At least two features may be present, but routine exclusions are incomplete. |
| `alternative_diagnosis_must_be_excluded` | A specific finding or red flag makes another cause a priority. |

## Evidence fields

`start` is inclusive and `end` is exclusive, using Python/Unicode character offsets into the exact narrative. `pdf_page` is the 1-based physical PDF page, not the printed page number.
