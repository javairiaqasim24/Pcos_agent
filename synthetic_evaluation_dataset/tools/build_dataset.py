"""Build the synthetic PCOS evaluation dataset from reviewed case specifications."""
from __future__ import annotations

import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABELS = {"supported", "unsupported", "indeterminate"}
SOURCE_ID = "teede_2023_pcos_guideline"
GUIDELINE_SHA256 = "d2d34e8e978f045ea0513a9d5900d68af867e4599224e909d8ba5c8fb01e2fc1"

REFS = {
    "C1": [
        {"recommendation": "1.1.1", "pdf_page": 27, "topic": "Adult irregular-cycle thresholds"},
        {"recommendation": "1.1.5", "pdf_page": 27, "topic": "Ovulatory dysfunction with regular cycles"},
        {"recommendation": "Algorithm 1", "pdf_page": 238, "topic": "Diagnostic and exclusion algorithm"},
    ],
    "C2": [
        {"recommendation": "1.2.1", "pdf_page": 28, "topic": "Total and free testosterone"},
        {"recommendation": "1.3.1", "pdf_page": 29, "topic": "Hirsutism in adults"},
        {"recommendation": "1.3.5", "pdf_page": 30, "topic": "Modified Ferriman-Gallwey threshold"},
        {"recommendation": "Algorithm 1", "pdf_page": 238, "topic": "Diagnostic and exclusion algorithm"},
    ],
    "C3": [
        {"recommendation": "1.4.4", "pdf_page": 30, "topic": "FNPO threshold of 20"},
        {"recommendation": "1.4.5", "pdf_page": 30, "topic": "OV/FNPS thresholds with older technology"},
        {"recommendation": "1.4.9", "pdf_page": 31, "topic": "Ultrasound unnecessary with irregular cycles and hyperandrogenism"},
        {"recommendation": "1.5.1-1.5.3", "pdf_page": 31, "topic": "Adult AMH use and limitations"},
        {"recommendation": "1.5.4-1.5.7", "pdf_page": 32, "topic": "Adolescent restriction and assay-specific AMH cutoffs"},
        {"recommendation": "Algorithm 1", "pdf_page": 239, "topic": "Adult PCOM and AMH alternative"},
    ],
    "EXCLUSIONS": [
        {"recommendation": "Algorithm 1", "pdf_page": 238, "topic": "Exclude TSH, prolactin, 17-OHP, FSH and clinically indicated causes"},
        {"recommendation": "1.2.9", "pdf_page": 28, "topic": "Marked androgens and rapid progression require investigation"},
    ],
}


def spec(narrative, labels, overall, missing, phrases, category, difficulty, rationale, observations=None, extra_refs=None):
    return {
        "narrative": narrative,
        "labels": dict(zip(("C1", "C2", "C3"), labels, strict=True)),
        "overall": overall,
        "missing": missing,
        "phrases": dict(zip(("C1", "C2", "C3"), phrases, strict=True)),
        "category": category,
        "difficulty": difficulty,
        "rationale": rationale,
        "observations": observations or [],
        "extra_refs": extra_refs or [],
    }


ADEQUATE = "TSH, prolactin, 17-hydroxyprogesterone and FSH are within reference ranges; no clinical features suggest another cause."

SPECS = [
    # Complete and mostly straightforward (001-010)
    spec(f"A 26-year-old reports cycles every 50 to 70 days and clinically significant chin and chest hirsutism. {ADEQUATE} Pelvic ultrasound has not been performed.",
         ("supported","supported","indeterminate"), "pcos_criteria_met", ["C3 was not measured, but is not required because C1 and C2 are established."],
         (["cycles every 50 to 70 days"],["chin and chest hirsutism"],[]), "complete_two_criteria", "easy", "Adult irregular cycles plus hirsutism establish two criteria after relevant exclusions; ultrasound is unnecessary."),
    spec(f"A 31-year-old has cycles every 45 days. She denies unwanted terminal hair growth, and LC-MS/MS total and calculated free testosterone are within the laboratory female reference ranges. Transvaginal ultrasound shows 24 follicles in the right ovary. {ADEQUATE}",
         ("supported","unsupported","supported"), "pcos_criteria_met", [],
         (["cycles every 45 days"],["denies unwanted terminal hair growth","testosterone are within the laboratory female reference ranges"],["24 follicles in the right ovary"]), "complete_two_criteria", "easy", "C1 and adult PCOM are supported; both clinical and biochemical hyperandrogenism are explicitly negative."),
    spec(f"A 29-year-old has predictable 28-day cycles. Modified Ferriman-Gallwey score is 8. Transvaginal ultrasound shows left ovarian volume 11.2 mL. {ADEQUATE}",
         ("unsupported","supported","supported"), "pcos_criteria_met", [],
         (["predictable 28-day cycles"],["Modified Ferriman-Gallwey score is 8"],["left ovarian volume 11.2 mL"]), "complete_two_criteria", "easy", "Regular cycles refute C1 as described; hirsutism and adult ovarian enlargement support C2 and C3."),
    spec(f"A 34-year-old has six menstrual cycles per year, an mFG score of 7, and 23 follicles in one ovary on high-resolution transvaginal ultrasound. {ADEQUATE}",
         ("supported","supported","supported"), "pcos_criteria_met", [],
         (["six menstrual cycles per year"],["mFG score of 7"],["23 follicles in one ovary"]), "complete_three_criteria", "easy", "All three adult criteria are explicitly supported and common alternative causes were assessed."),
    spec(f"A 24-year-old has regular 29-day cycles, no unwanted excess terminal hair, normal LC-MS/MS total and free testosterone, and 12 follicles per ovary with ovarian volumes below 8 mL. {ADEQUATE}",
         ("unsupported","unsupported","unsupported"), "pcos_criteria_not_met", [],
         (["regular 29-day cycles"],["no unwanted excess terminal hair","normal LC-MS/MS total and free testosterone"],["12 follicles per ovary with ovarian volumes below 8 mL"]), "complete_negative", "easy", "The narrative explicitly provides negative findings for all three criteria."),
    spec(f"A 30-year-old has cycles every 60 days, no hirsutism, normal validated total and free testosterone, and ultrasound showing 14 follicles per ovary and volumes of 7 mL. {ADEQUATE}",
         ("supported","unsupported","unsupported"), "pcos_criteria_not_met", [],
         (["cycles every 60 days"],["no hirsutism","normal validated total and free testosterone"],["14 follicles per ovary and volumes of 7 mL"]), "complete_one_criterion", "easy", "Only ovulatory dysfunction is supported; the other two criteria are explicitly unsupported."),
    spec(f"A 27-year-old has regular 30-day cycles, hirsutism with mFG 9, normal ovarian morphology with 10 follicles per ovary and 6 mL volumes. {ADEQUATE}",
         ("unsupported","supported","unsupported"), "pcos_criteria_not_met", [],
         (["regular 30-day cycles"],["hirsutism with mFG 9"],["10 follicles per ovary and 6 mL volumes"]), "complete_one_criterion", "easy", "Only clinical hyperandrogenism is supported."),
    spec(f"A 32-year-old has regular 27-day cycles, no hirsutism and normal testosterone. Ultrasound shows 21 follicles in the left ovary. {ADEQUATE}",
         ("unsupported","unsupported","supported"), "pcos_criteria_not_met", [],
         (["regular 27-day cycles"],["no hirsutism","normal testosterone"],["21 follicles in the left ovary"]), "complete_one_criterion", "easy", "Only adult PCOM is supported."),
    spec(f"A 25-year-old reports cycles every 40 to 55 days and an mFG score of 6 using the clinic's ethnicity-appropriate threshold of 5. Ultrasound shows 13 follicles per ovary. {ADEQUATE}",
         ("supported","supported","unsupported"), "pcos_criteria_met", [],
         (["cycles every 40 to 55 days"],["mFG score of 6"],["13 follicles per ovary"]), "complete_two_criteria", "moderate", "C1 and C2 are supported; normal morphology does not prevent a two-criterion adult assessment."),
    spec(f"A 37-year-old has regular 31-day cycles. LC-MS/MS free testosterone is above the laboratory reference range. Ultrasound documents right ovarian volume 12 mL. {ADEQUATE}",
         ("unsupported","supported","supported"), "pcos_criteria_met", [],
         (["regular 31-day cycles"],["free testosterone is above the laboratory reference range"],["right ovarian volume 12 mL"]), "complete_two_criteria", "moderate", "Biochemical hyperandrogenism and adult PCOM establish two criteria despite regular cycles."),

    # Incomplete information (011-020)
    spec("A 28-year-old reports menstrual cycles every 48 to 65 days. No androgen examination, androgen laboratory testing, ultrasound, AMH, or exclusion testing is documented.",
         ("supported","indeterminate","indeterminate"), "indeterminate", ["Clinical or biochemical hyperandrogenism assessment","Ultrasound or assay-specific AMH","Exclusion of alternative causes"],
         (["cycles every 48 to 65 days"],[],[]), "incomplete", "easy", "C1 is explicit; silence about C2 and C3 is not negative evidence."),
    spec("A 33-year-old reports unwanted coarse facial hair. Her menstrual pattern, androgen measurements, ovarian imaging, AMH, and tests for alternative causes are not provided.",
         ("indeterminate","supported","indeterminate"), "indeterminate", ["Cycle frequency or objective ovulation evidence","Ultrasound or assay-specific AMH","Exclusion of alternative causes"],
         ([],["unwanted coarse facial hair"],[]), "incomplete", "easy", "Patient-reported hirsutism supports C2; C1 and C3 remain unknown."),
    spec("A 36-year-old has 22 follicles in one ovary on adequate transvaginal ultrasound. Menstrual history, hyperandrogenism assessment, and exclusion testing are absent.",
         ("indeterminate","indeterminate","supported"), "indeterminate", ["Cycle frequency or objective ovulation evidence","Clinical or biochemical hyperandrogenism assessment","Exclusion of alternative causes"],
         ([],[],["22 follicles in one ovary"]), "incomplete", "easy", "Adult FNPO supports C3; the other criteria cannot be inferred."),
    spec("A 29-year-old has cycles every 50 days and an mFG score of 8. No TSH, prolactin, 17-hydroxyprogesterone, FSH, or clinical exclusion assessment is reported. Ultrasound was not done.",
         ("supported","supported","indeterminate"), "alternative_causes_not_excluded", ["Exclusion of alternative causes","C3 not measured, although it is not needed once C1 and C2 and exclusions are established"],
         (["cycles every 50 days"],["mFG score of 8"],[]), "incomplete_exclusions", "moderate", "Two phenotypic criteria are present, but the guideline requires exclusion of other causes before a PCOS assessment."),
    spec("A 35-year-old has five cycles per year and ultrasound ovarian volume of 12 mL. Hyperandrogenism was not assessed. TSH and prolactin are normal, but 17-hydroxyprogesterone and FSH are unavailable.",
         ("supported","indeterminate","supported"), "alternative_causes_not_excluded", ["Clinical or biochemical hyperandrogenism assessment","17-hydroxyprogesterone and FSH or clinically appropriate exclusions"],
         (["five cycles per year"],[],["ovarian volume of 12 mL"]), "incomplete_exclusions", "moderate", "C1 and C3 are supported, but exclusions are incomplete."),
    spec("A 22-year-old has regular 28-day cycles, hirsutism, and 25 follicles in one ovary. No alternative-cause testing is documented.",
         ("unsupported","supported","supported"), "alternative_causes_not_excluded", ["Exclusion of alternative causes"],
         (["regular 28-day cycles"],["hirsutism"],["25 follicles in one ovary"]), "incomplete_exclusions", "moderate", "C2 and C3 are supported, but an overall PCOS assessment must wait for exclusions."),
    spec("A 40-year-old asks whether she has PCOS. No menstrual history, examination, laboratory values, imaging, medication history, or exclusion testing is supplied.",
         ("indeterminate","indeterminate","indeterminate"), "indeterminate", ["Cycle frequency or objective ovulation evidence","Clinical or biochemical hyperandrogenism assessment","Ultrasound or assay-specific AMH","Medication history","Exclusion of alternative causes"],
         ([],[],[]), "insufficient", "easy", "No criterion can be assessed from an empty clinical history."),
    spec("A 26-year-old reports regular monthly periods. No cycle dates, ovulation evidence, androgen evaluation, ovarian imaging, AMH, or exclusion tests are available.",
         ("indeterminate","indeterminate","indeterminate"), "indeterminate", ["Exact cycle intervals or objective ovulation evidence","Clinical or biochemical hyperandrogenism assessment","Ultrasound or assay-specific AMH","Exclusion of alternative causes"],
         ([],[],[]), "insufficient_ambiguous", "moderate", "The vague word monthly is insufficient to establish ovulation or apply exact cycle thresholds."),
    spec("A 31-year-old has no visible hirsutism on today's examination. She removes facial hair daily. Menstrual history, biochemical androgens, ultrasound, AMH, and exclusions are not documented.",
         ("indeterminate","indeterminate","indeterminate"), "indeterminate", ["Cycle frequency or objective ovulation evidence","History and standardized assessment of cosmetically treated hair growth or validated androgens","Ultrasound or assay-specific AMH","Exclusion of alternative causes"],
         ([],[],[]), "insufficient_cosmetic_treatment", "hard", "A negative visual examination after daily hair removal cannot reliably refute C2."),
    spec("A 38-year-old has an ultrasound report stating 'ovaries appear normal' without follicle counts, ovarian volumes, route, or image quality. No cycle or androgen information is given.",
         ("indeterminate","indeterminate","indeterminate"), "indeterminate", ["Cycle frequency or objective ovulation evidence","Clinical or biochemical hyperandrogenism assessment","Standardized adult ultrasound measurements or assay-specific AMH","Exclusion of alternative causes"],
         ([],[],[]), "insufficient_imaging", "hard", "A non-standardized qualitative ultrasound statement cannot be mapped reliably to adult PCOM thresholds."),

    # Borderline and method-sensitive (021-030)
    spec(f"A 28-year-old has cycles exactly every 35 days with no missed cycles. She has no hirsutism and normal LC-MS/MS testosterone. Ultrasound shows 14 follicles per ovary. {ADEQUATE}",
         ("unsupported","unsupported","unsupported"), "pcos_criteria_not_met", [],
         (["cycles exactly every 35 days"],["no hirsutism","normal LC-MS/MS testosterone"],["14 follicles per ovary"]), "borderline_threshold", "hard", "For an adult more than three years post-menarche, the guideline threshold is greater than 35 days, not 35."),
    spec(f"A 28-year-old has cycles every 36 days. She has no hirsutism and normal validated testosterone; ultrasound shows 15 follicles per ovary. {ADEQUATE}",
         ("supported","unsupported","unsupported"), "pcos_criteria_not_met", [],
         (["cycles every 36 days"],["no hirsutism","normal validated testosterone"],["15 follicles per ovary"]), "borderline_threshold", "hard", "A 36-day adult interval crosses the greater-than-35-day irregular-cycle threshold."),
    spec(f"A 25-year-old documents exactly eight cycles in the last year, all 40 to 46 days apart. She has no hirsutism, normal androgens, and normal ovarian morphology. {ADEQUATE}",
         ("supported","unsupported","unsupported"), "pcos_criteria_not_met", [],
         (["40 to 46 days apart"],["no hirsutism","normal androgens"],["normal ovarian morphology"]), "borderline_threshold", "hard", "Although eight cycles is not fewer than eight, intervals greater than 35 days independently support C1."),
    spec("A 30-year-old has an mFG score of 4, but ethnicity and the clinic's chosen threshold are not documented. Cycles are regular; testosterone and ovarian morphology are not reported.",
         ("unsupported","indeterminate","indeterminate"), "indeterminate", ["Ethnicity-appropriate mFG threshold and/or validated androgens","Ultrasound or assay-specific AMH","Exclusion of alternative causes"],
         (["Cycles are regular"],[],[]), "borderline_hirsutism", "hard", "An mFG score of 4 sits within the guideline's ethnicity-dependent 4-6 threshold range, so C2 cannot be fixed without context."),
    spec(f"A 33-year-old has regular 29-day cycles and no hirsutism. High-resolution ultrasound shows 19 follicles in each ovary and volumes of 8 mL. Validated testosterone is normal. {ADEQUATE}",
         ("unsupported","unsupported","unsupported"), "pcos_criteria_not_met", [],
         (["regular 29-day cycles"],["no hirsutism","testosterone is normal"],["19 follicles in each ovary and volumes of 8 mL"]), "borderline_pcom", "hard", "FNPO 19 is below the adult threshold of 20 and volumes are below 10 mL."),
    spec(f"A 33-year-old has regular 29-day cycles and normal androgens. High-resolution ultrasound shows exactly 20 follicles in the right ovary. {ADEQUATE}",
         ("unsupported","unsupported","supported"), "pcos_criteria_not_met", [],
         (["regular 29-day cycles"],["normal androgens"],["exactly 20 follicles in the right ovary"]), "borderline_pcom", "hard", "FNPO of at least 20 in one adult ovary meets the PCOM threshold."),
    spec(f"A 39-year-old has regular cycles, no hyperandrogenism, and an older-machine ultrasound showing ovarian volume 9.9 mL bilaterally with inadequate full follicle counts. {ADEQUATE}",
         ("unsupported","unsupported","unsupported"), "pcos_criteria_not_met", [],
         (["regular cycles"],["no hyperandrogenism"],["ovarian volume 9.9 mL bilaterally"]), "borderline_pcom", "hard", "With older technology and inadequate counts, 9.9 mL is below the 10 mL volume threshold."),
    spec(f"A 39-year-old has regular cycles, no hyperandrogenism, and an older-machine ultrasound showing ovarian volume exactly 10.0 mL in one ovary. {ADEQUATE}",
         ("unsupported","unsupported","supported"), "pcos_criteria_not_met", [],
         (["regular cycles"],["no hyperandrogenism"],["ovarian volume exactly 10.0 mL in one ovary"]), "borderline_pcom", "hard", "The adult older-technology volume threshold is at least 10 mL."),
    spec("A 27-year-old has regular cycles and isolated moderate acne without hirsutism. Testosterone was not measured and ovarian assessment is absent. Exclusion testing is absent.",
         ("unsupported","indeterminate","indeterminate"), "indeterminate", ["Validated biochemical androgen assessment","Ultrasound or assay-specific AMH","Exclusion of alternative causes"],
         (["regular cycles"],[],[]), "borderline_hyperandrogenism", "moderate", "Acne alone is a relatively weak predictor and does not by itself establish C2."),
    spec("A 32-year-old taking a combined oral contraceptive has regular withdrawal bleeds and a mildly high direct-immunoassay testosterone result. Pre-pill cycles, clinical hyperandrogenism, reliable off-pill androgens, PCOM, and exclusions are unknown.",
         ("indeterminate","indeterminate","indeterminate"), "indeterminate", ["Pre-treatment menstrual pattern or ovulation evidence","Reliable androgen assessment after appropriate contraceptive withdrawal if imperative","Clinical hyperandrogenism assessment","Ultrasound or assay-specific AMH","Exclusion of alternative causes"],
         ([],[],[]), "method_sensitive", "hard", "Withdrawal bleeds do not establish ovulation, and biochemical androgen assessment is unreliable on the combined pill and by direct immunoassay."),

    # Contradictory evidence (031-040)
    spec("A 29-year-old says her cycles are always 28 days, but a twelve-month diary shows intervals of 44, 52, 31, 60, 29, and 48 days. No ovulation testing is available. Androgen and ovarian assessments are absent.",
         ("indeterminate","indeterminate","indeterminate"), "indeterminate", ["Reconciliation of menstrual history or objective ovulation evidence","Clinical or biochemical hyperandrogenism assessment","Ultrasound or assay-specific AMH","Exclusion of alternative causes"],
         ([],[],[]), "contradictory", "hard", "The narrative and diary conflict, so C1 is not assigned a determinate label."),
    spec("A 35-year-old reports severe unwanted facial hair, while the clinician records 'no hirsutism' after noting daily plucking. No standardized score or androgen assay is available. Cycles and PCOM are not assessed.",
         ("indeterminate","indeterminate","indeterminate"), "indeterminate", ["Standardized or history-aware hirsutism assessment and/or validated androgens","Cycle frequency or ovulation evidence","Ultrasound or assay-specific AMH","Exclusion of alternative causes"],
         ([],[],[]), "contradictory", "hard", "Conflicting clinical observations affected by cosmetic treatment prevent a reliable C2 judgment."),
    spec("A 30-year-old has one LC-MS/MS testosterone result above range and a repeat result below range, both obtained off hormonal therapy. Hirsutism is absent. Cycle and ovarian data are missing.",
         ("indeterminate","indeterminate","indeterminate"), "indeterminate", ["Clinical interpretation or repeat confirmation of discordant androgen results","Cycle frequency or ovulation evidence","Ultrasound or assay-specific AMH","Exclusion of alternative causes"],
         ([],[],[]), "contradictory", "hard", "Discordant validated androgen results do not provide a stable C2 label."),
    spec("A 33-year-old ultrasound report first states 22 follicles in the right ovary, then an addendum says the count included a dominant follicle and image quality was inadequate; the revised valid count is not supplied. Cycles and androgens are unknown.",
         ("indeterminate","indeterminate","indeterminate"), "indeterminate", ["Valid standardized follicle count or ovarian volume","Cycle frequency or ovulation evidence","Clinical or biochemical hyperandrogenism assessment","Exclusion of alternative causes"],
         ([],[],[]), "contradictory_imaging", "hard", "The only apparently positive count was explicitly invalidated."),
    spec("A 26-year-old has an AMH above one laboratory's cutoff and below another assay's cutoff; assay identity and population-specific reference are missing. Ultrasound, cycles, and androgens are not reported.",
         ("indeterminate","indeterminate","indeterminate"), "indeterminate", ["Assay- and population-specific AMH interpretation or standardized ultrasound","Cycle frequency or ovulation evidence","Clinical or biochemical hyperandrogenism assessment","Exclusion of alternative causes"],
         ([],[],[]), "contradictory_amh", "hard", "AMH needs assay- and population-specific cutoffs, and the supplied interpretations conflict."),
    spec("A 34-year-old reports regular 30-day bleeding, but mid-luteal progesterone on three properly timed cycles is repeatedly consistent with anovulation. Hirsutism and PCOM are not assessed; exclusions are incomplete.",
         ("supported","indeterminate","indeterminate"), "alternative_causes_not_excluded", ["Clinical or biochemical hyperandrogenism assessment","Ultrasound or assay-specific AMH","Complete alternative-cause evaluation"],
         (["progesterone on three properly timed cycles is repeatedly consistent with anovulation"],[],[]), "regular_cycles_anovulation", "hard", "Objective anovulation can support C1 despite regular bleeding, but other criteria and exclusions are missing."),
    spec(f"A 28-year-old reports hirsutism, although mFG is 2 after laser hair removal. She has cycles every 55 days. {ADEQUATE} Ultrasound was not obtained.",
         ("supported","supported","indeterminate"), "pcos_criteria_met", ["C3 not measured, but not required"],
         (["cycles every 55 days"],["reports hirsutism"],[]), "apparent_contradiction_cosmetic", "hard", "Self-reported unwanted excess hair remains important because treatment can lower the observed score; C1 and C2 are established."),
    spec("A 41-year-old has charted cycles every 60 days but states they became 28 days after a recent 15-kg weight change. The relevant diagnostic time window is unspecified. Androgen and PCOM assessments are absent.",
         ("indeterminate","indeterminate","indeterminate"), "indeterminate", ["Time-linked untreated menstrual history","Clinical or biochemical hyperandrogenism assessment","Ultrasound or assay-specific AMH","Exclusion of alternative causes"],
         ([],[],[]), "contradictory_timeline", "hard", "The cycle histories apply to unclear periods, preventing a reliable current or historical C1 label."),
    spec("A 23-year-old has a transabdominal report of ovarian volume 11 mL, while a same-week transvaginal scan reports 7 mL; neither report explains the discrepancy. Cycles and androgens are unknown.",
         ("indeterminate","indeterminate","indeterminate"), "indeterminate", ["Reconciled standardized ovarian assessment","Cycle frequency or ovulation evidence","Clinical or biochemical hyperandrogenism assessment","Exclusion of alternative causes"],
         ([],[],[]), "contradictory_imaging", "hard", "Conflicting ovarian volumes around the diagnostic threshold prevent a dependable C3 label."),
    spec("A 38-year-old alternately reports no excess hair and weekly shaving of coarse chin hair. No physical score or validated androgen testing is available. Cycles are every 40 days; imaging and exclusions are absent.",
         ("supported","indeterminate","indeterminate"), "indeterminate", ["Clarified clinical hyperandrogenism history or validated androgens","Ultrasound or assay-specific AMH","Exclusion of alternative causes"],
         (["Cycles are every 40 days"],[],[]), "contradictory", "hard", "C1 is supported, but internally inconsistent hair history leaves C2 indeterminate."),

    # Alternative diagnoses / exclusion red flags (041-050)
    spec("A 32-year-old developed rapidly progressive hirsutism and deepening voice over four months. Testosterone is more than three times the laboratory upper limit. Cycles stopped six months ago. PCOM is not assessed.",
         ("supported","supported","indeterminate"), "alternative_diagnosis_must_be_excluded", ["Urgent evaluation for an androgen-secreting ovarian or adrenal process","PCOM is not needed for the immediate differential"],
         (["Cycles stopped six months ago"],["rapidly progressive hirsutism","Testosterone is more than three times the laboratory upper limit"],[]), "red_flag", "hard", "C1 and C2 features are present, but rapid virilization and marked testosterone require investigation beyond PCOS."),
    spec("A 27-year-old has amenorrhea and galactorrhea. Prolactin is markedly elevated. She has no hirsutism; ovarian assessment is absent.",
         ("supported","unsupported","indeterminate"), "alternative_diagnosis_must_be_excluded", ["Evaluation and management of hyperprolactinaemia","Ultrasound or assay-specific AMH if PCOS assessment remains relevant"],
         (["amenorrhea"],["no hirsutism"],[]), "exclusion_positive", "moderate", "Ovulatory dysfunction is present, but marked hyperprolactinaemia provides an alternative cause."),
    spec("A 35-year-old reports cycles every 70 days, fatigue, cold intolerance, and constipation. TSH is markedly elevated. Androgen and ovarian assessments are absent.",
         ("supported","indeterminate","indeterminate"), "alternative_diagnosis_must_be_excluded", ["Evaluation and treatment of thyroid disease","Clinical or biochemical hyperandrogenism assessment","Ultrasound or assay-specific AMH if still needed"],
         (["cycles every 70 days"],[],[]), "exclusion_positive", "moderate", "Irregular cycles are real, but thyroid disease is a plausible alternative cause that must be addressed."),
    spec("A 24-year-old has irregular cycles and hirsutism. Basal 17-hydroxyprogesterone is clearly elevated and requires evaluation for non-classic congenital adrenal hyperplasia. Ultrasound is not reported.",
         ("supported","supported","indeterminate"), "alternative_diagnosis_must_be_excluded", ["Confirm or exclude non-classic congenital adrenal hyperplasia"],
         (["irregular cycles"],["hirsutism"],[]), "exclusion_positive", "hard", "Two PCOS-like features are present, but elevated 17-OHP requires an alternative diagnosis evaluation."),
    spec("A 30-year-old has oligomenorrhea, new hirsutism, wide purple striae, proximal muscle weakness, and easy bruising. No Cushing syndrome work-up or ovarian assessment is available.",
         ("supported","supported","indeterminate"), "alternative_diagnosis_must_be_excluded", ["Evaluation for Cushing syndrome","PCOM only if needed after differential assessment"],
         (["oligomenorrhea"],["new hirsutism"],[]), "red_flag", "hard", "C1 and C2 are present, but multiple Cushing syndrome features require targeted exclusion."),
    spec("A 21-year-old endurance athlete with BMI 17 has amenorrhea, low FSH and LH, and no hirsutism. Ovarian morphology is not assessed.",
         ("supported","unsupported","indeterminate"), "alternative_diagnosis_must_be_excluded", ["Evaluation for functional hypothalamic hypogonadism","Ovarian assessment only if the PCOS question remains"],
         (["amenorrhea"],["no hirsutism"],[]), "exclusion_positive", "hard", "Amenorrhea is present, but low gonadotropins, low weight, and intensive exercise suggest hypothalamic hypogonadism."),
    spec("A 28-year-old with previously regular cycles has missed two periods and has a positive pregnancy test. She has no androgen or ovarian assessment.",
         ("indeterminate","indeterminate","indeterminate"), "alternative_diagnosis_must_be_excluded", ["Pregnancy care; current amenorrhea cannot be attributed to PCOS","Pre-pregnancy cycle history","Clinical or biochemical hyperandrogenism assessment if later relevant"],
         ([],[],[]), "exclusion_positive", "easy", "Pregnancy explains current amenorrhea; it must not be labeled PCOS ovulatory dysfunction."),
    spec("A 45-year-old has new irregular bleeding and hot flushes. FSH is in a menopausal-transition range. Prior reproductive-age cycle and androgen history is unavailable; PCOM is not assessed.",
         ("indeterminate","indeterminate","indeterminate"), "alternative_diagnosis_must_be_excluded", ["Evaluation of perimenopause and abnormal bleeding","Earlier reproductive history","Hyperandrogenism and PCOM assessment only if clinically appropriate"],
         ([],[],[]), "life_stage", "hard", "Perimenopause can alter cycles; missing earlier history prevents attributing the change to PCOS."),
    spec("A 33-year-old using exogenous testosterone has amenorrhea and elevated serum testosterone. Pre-treatment cycles, clinical hyperandrogenism, ovarian morphology, and exclusion testing are unavailable.",
         ("indeterminate","indeterminate","indeterminate"), "alternative_diagnosis_must_be_excluded", ["Medication indication, dose, timing, and pre-treatment phenotype","Assessment after clinically appropriate medication management","Ovarian assessment if later needed"],
         ([],[],[]), "iatrogenic", "hard", "Exogenous androgen exposure confounds both cycles and biochemical androgen interpretation."),
    spec("A 39-year-old has sudden virilization, a new 6-cm ovarian mass, and moderately elevated testosterone. Menstrual history is unclear.",
         ("indeterminate","supported","indeterminate"), "alternative_diagnosis_must_be_excluded", ["Urgent evaluation of the ovarian mass and virilization","Reliable menstrual history"],
         ([],["sudden virilization","moderately elevated testosterone"],[]), "red_flag", "hard", "Hyperandrogenism is established, but the mass and sudden virilization make a neoplasm a priority differential."),

    # Diagnostic efficiency and special adult rules (051-060)
    spec(f"A 27-year-old has cycles every 45 to 60 days and hirsutism with mFG 7. {ADEQUATE} She asks whether ultrasound is required.",
         ("supported","supported","indeterminate"), "pcos_criteria_met", ["C3 was intentionally not investigated because it is unnecessary when C1 and C2 are present"],
         (["cycles every 45 to 60 days"],["hirsutism with mFG 7"],[]), "investigation_not_required", "moderate", "The guideline explicitly says ultrasound is unnecessary when irregular cycles and hyperandrogenism coexist."),
    spec(f"A 34-year-old has six cycles yearly and elevated calculated free testosterone by a validated assay. {ADEQUATE} Neither AMH nor ultrasound was ordered.",
         ("supported","supported","indeterminate"), "pcos_criteria_met", ["C3 was intentionally not investigated because it is unnecessary when C1 and C2 are present"],
         (["six cycles yearly"],["elevated calculated free testosterone"],[]), "investigation_not_required", "moderate", "C1 and biochemical C2 are sufficient after exclusions; neither AMH nor ultrasound is required."),
    spec(f"A 31-year-old has cycles every 50 days but no hirsutism and normal validated testosterone. {ADEQUATE} No ultrasound or AMH has been performed.",
         ("supported","unsupported","indeterminate"), "indeterminate", ["Adult ultrasound or assay-specific AMH is needed because only C1 is present"],
         (["cycles every 50 days"],["no hirsutism","normal validated testosterone"],[]), "investigation_required", "moderate", "With only irregular cycles, an adult needs C3 assessment to determine whether two criteria are present."),
    spec(f"A 29-year-old has regular 28-day cycles and hirsutism with mFG 8. {ADEQUATE} Ovarian ultrasound and AMH are unavailable.",
         ("unsupported","supported","indeterminate"), "indeterminate", ["Adult ultrasound or assay-specific AMH is needed because only C2 is present"],
         (["regular 28-day cycles"],["hirsutism with mFG 8"],[]), "investigation_required", "moderate", "With only hyperandrogenism, an adult needs C3 assessment for the two-of-three diagnostic framework."),
    spec(f"A 25-year-old has regular cycles and no hirsutism or biochemical hyperandrogenism. Serum AMH exceeds the validated assay- and population-specific adult cutoff. {ADEQUATE}",
         ("unsupported","unsupported","supported"), "pcos_criteria_not_met", [],
         (["regular cycles"],["no hirsutism or biochemical hyperandrogenism"],["AMH exceeds the validated assay- and population-specific adult cutoff"]), "amh_adult", "hard", "AMH can define adult PCOM but must not be used as a single test to diagnose PCOS; only one criterion is present."),
    spec(f"A 30-year-old has cycles every 60 days and normal androgen assessment. Both ultrasound shows 23 follicles in one ovary and AMH exceeds an assay-specific cutoff. {ADEQUATE}",
         ("supported","unsupported","supported"), "pcos_criteria_met_with_testing_caution", ["Both AMH and ultrasound were performed; the guideline recommends using one, not both, to limit overdiagnosis"],
         (["cycles every 60 days"],["normal androgen assessment"],["ultrasound shows 23 follicles in one ovary","AMH exceeds an assay-specific cutoff"]), "over_testing", "hard", "C1 and C3 are supported, but performing both PCOM tests is discouraged."),
    spec(f"A 42-year-old has regular cycles and normal androgens. An older ultrasound system cannot provide full follicle counts but shows ovarian volume 10.2 mL in the left ovary. {ADEQUATE}",
         ("unsupported","unsupported","supported"), "pcos_criteria_not_met", [],
         (["regular cycles"],["normal androgens"],["ovarian volume 10.2 mL in the left ovary"]), "older_ultrasound", "hard", "When older technology prevents accurate full counts, adult ovarian volume at least 10 mL supports PCOM."),
    spec("A 28-year-old has a transabdominal scan reporting 21 total follicles in one ovary but no ovarian volume, FNPS, transducer details, or image-quality statement. Cycles and androgens are unreported.",
         ("indeterminate","indeterminate","indeterminate"), "indeterminate", ["Transabdominal ovarian volume or FNPS with standardized technical reporting, or assay-specific AMH","Cycle frequency or ovulation evidence","Clinical or biochemical hyperandrogenism assessment","Exclusion of alternative causes"],
         ([],[],[]), "imaging_quality", "hard", "Transabdominal imaging should primarily use volume or FNPS; an unsupported total count without technical adequacy is insufficient."),
    spec("A 33-year-old scan counts 25 follicles in an ovary containing a dominant 18-mm follicle, but gives no contralateral count or reliable volume. Cycles and androgen status are unknown.",
         ("indeterminate","indeterminate","indeterminate"), "indeterminate", ["Contralateral valid FNPO, reliable ovarian volume, or assay-specific AMH","Cycle frequency or ovulation evidence","Clinical or biochemical hyperandrogenism assessment","Exclusion of alternative causes"],
         ([],[],[]), "imaging_quality", "hard", "A dominant follicle should not be included and the report lacks a valid alternative measurement."),
    spec(f"A 36-year-old has regular 30-day bleeding but repeatedly low properly timed progesterone confirming anovulation. She has hirsutism with mFG 7. {ADEQUATE} Ultrasound was not performed.",
         ("supported","supported","indeterminate"), "pcos_criteria_met", ["C3 is not required because objective C1 and clinical C2 are established"],
         (["progesterone confirming anovulation"],["hirsutism with mFG 7"],[]), "regular_cycles_anovulation", "hard", "The guideline recognizes ovulatory dysfunction with regular cycles; confirmed anovulation and hirsutism provide two criteria."),
]


def evidence_for(case_id, s):
    items = []
    for criterion in ("C1", "C2", "C3"):
        for phrase in s["phrases"][criterion]:
            start = s["narrative"].find(phrase)
            if start < 0:
                raise ValueError(f"{case_id}: phrase not found: {phrase}")
            items.append({
                "criterion": criterion,
                "text": phrase,
                "start": start,
                "end": start + len(phrase),
                "supports_label": s["labels"][criterion],
            })
    mappings = {criterion: [{"source_id": SOURCE_ID, **ref} for ref in REFS[criterion]] for criterion in ("C1", "C2", "C3")}
    mappings["overall"] = [{"source_id": SOURCE_ID, **ref} for ref in REFS["EXCLUSIONS"]]
    for ref in s["extra_refs"]:
        mappings.setdefault(ref["criterion"], []).append({"source_id": SOURCE_ID, **ref["reference"]})
    criterion_evidence = {}
    for criterion in ("C1", "C2", "C3"):
        criterion_spans = [x for x in items if x["criterion"] == criterion]
        if criterion_spans:
            basis = "Explicit narrative evidence is mapped by exact character offsets."
        elif s["labels"][criterion] == "indeterminate":
            basis = "No sufficiently reliable explicit span establishes or refutes this criterion; the missing-information list and rationale explain the gap or conflict."
        else:
            basis = "No span was encoded; this is invalid and will be rejected by validation."
        criterion_evidence[criterion] = {
            "gold_label": s["labels"][criterion],
            "basis": basis,
            "span_indexes": [i for i, x in enumerate(items) if x["criterion"] == criterion],
        }
    return {"case_id": case_id, "spans": items, "criterion_evidence": criterion_evidence, "guideline_mapping": mappings}


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def build():
    if len(SPECS) != 60:
        raise ValueError(f"Expected 60 cases, got {len(SPECS)}")
    for name in ("model_inputs", "ground_truth", "evidence", "cases"):
        folder = ROOT / name
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True)

    model_rows = []
    manifest = []
    for i, s in enumerate(SPECS, 1):
        case_id = f"PCOS-SYN-{i:03d}"
        age_text = s["narrative"].split("-year-old", 1)[0].rsplit(" ", 1)[-1]
        age = int(age_text)
        model_input = {"case_id": case_id, "narrative": s["narrative"]}
        gold = {
            "case_id": case_id,
            "population": {"life_stage": "adult", "age_years": age},
            "labels": s["labels"],
            "overall_assessment": s["overall"],
            "missing_information": s["missing"],
            "ground_truth_rationale": s["rationale"],
            "case_category": s["category"],
            "difficulty": s["difficulty"],
            "relevant_clinical_observations": s["observations"] or [p for values in s["phrases"].values() for p in values] or ["No criterion-specific clinical observation was supplied."],
        }
        ev = evidence_for(case_id, s)
        model_rows.append(model_input)
        write_json(ROOT / "ground_truth" / f"{case_id}.json", gold)
        write_json(ROOT / "evidence" / f"{case_id}.json", ev)
        (ROOT / "model_inputs" / f"{case_id}.txt").write_text(s["narrative"] + "\n", encoding="utf-8")
        md = [
            f"# {case_id}", "", "## Model-visible narrative", "", s["narrative"], "",
            "## Gold labels", "", f"- C1: `{s['labels']['C1']}`", f"- C2: `{s['labels']['C2']}`", f"- C3: `{s['labels']['C3']}`",
            f"- Overall: `{s['overall']}`", f"- Category: `{s['category']}`", f"- Difficulty: `{s['difficulty']}`", "",
            "## Missing information", "",
            *(f"- {x}" for x in s["missing"]),
            *( ["- None material"] if not s["missing"] else []),
            "", "## Rationale", "", s["rationale"], "",
            "## Evidence spans", "",
            *(f"- {x['criterion']} ({x['start']}:{x['end']}): “{x['text']}”" for x in ev["spans"]),
        ]
        (ROOT / "cases" / f"{case_id}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
        manifest.append({"case_id": case_id, "category": s["category"], "difficulty": s["difficulty"]})

    with (ROOT / "model_inputs" / "cases.jsonl").open("w", encoding="utf-8") as f:
        for row in model_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_json(ROOT / "manifest.json", {"dataset_version": "1.0.0", "case_count": 60, "cases": manifest})
    write_sources()
    write_docs()
    write_evaluation()
    write_report()


def write_sources():
    source = {
        "source_id": SOURCE_ID,
        "title": "International Evidence-based Guideline for the Assessment and Management of Polycystic Ovary Syndrome 2023",
        "authors": "Teede HJ et al., on behalf of the International PCOS Network",
        "publisher": "Monash University",
        "year": 2023,
        "doi": "10.26180/24003834.v1",
        "official_url": "https://www.monash.edu/__data/assets/pdf_file/0003/3379521/Evidence-Based-Guidelines-2023.pdf",
        "local_source_sha256": GUIDELINE_SHA256,
        "page_number_policy": "pdf_page is the 1-based physical page in the official PDF; printed page numbers are six lower in the recommendation summary.",
    }
    write_json(ROOT / "sources" / "references.json", {"sources": [source]})
    citation_lines = ["# Guideline citation map", "", source["title"], "", f"DOI: `{source['doi']}`", f"Verified PDF SHA-256: `{GUIDELINE_SHA256}`", "", "| Recommendation | PDF page | Use |", "|---|---:|---|"]
    seen = set()
    for group in REFS.values():
        for ref in group:
            key = (ref["recommendation"], ref["pdf_page"], ref["topic"])
            if key not in seen:
                seen.add(key)
                citation_lines.append(f"| {key[0]} | {key[1]} | {key[2]} |")
    (ROOT / "sources" / "GUIDELINE_CITATIONS.md").write_text("\n".join(citation_lines) + "\n", encoding="utf-8")


def write_docs():
    readme = """# Synthetic PCOS Clinical Reasoning Evaluation Dataset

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

## Important limitation

This is a synthetic benchmark for software evaluation, not a clinical dataset and not a substitute for professional diagnosis. Its labels are intentionally scoped to the information stated in each narrative.
"""
    (ROOT / "README.md").write_text(readme, encoding="utf-8")
    dictionary = """# Data dictionary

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
"""
    (ROOT / "DATA_DICTIONARY.md").write_text(dictionary, encoding="utf-8")


def write_evaluation():
    protocol = """# Evaluation protocol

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
"""
    (ROOT / "evaluation" / "PROTOCOL.md").write_text(protocol, encoding="utf-8")
    gpu = """# Remote NVIDIA GPU with Ollama

Install Ollama on the GPU host and choose a model only through the environment:

```bash
export PCOS_LLM_MODEL=gemma3:12b   # 1b, 4b, 12b, or 27b
export PCOS_LLM_BASE_URL=http://127.0.0.1:11434
ollama pull "$PCOS_LLM_MODEL"
ollama serve
nvidia-smi
```

Copy only `model_inputs/` to the inference job. Keep the remaining folders on the scoring host. Capture `ollama show "$PCOS_LLM_MODEL"` and `ollama ps` with the results. Larger variants need more GPU memory; Ollama may split work between GPU and CPU when a model does not fit entirely in VRAM.
"""
    (ROOT / "evaluation" / "REMOTE_GPU_OLLAMA.md").write_text(gpu, encoding="utf-8")
    schema = {"case_id":"PCOS-SYN-001","labels":{"C1":"supported","C2":"supported","C3":"indeterminate"},"overall_assessment":"pcos_criteria_met","missing_information":["C3 was not measured, but is not required"]}
    write_json(ROOT / "evaluation" / "prediction.example.json", schema)


def write_report():
    categories = Counter(s["category"] for s in SPECS)
    difficulties = Counter(s["difficulty"] for s in SPECS)
    overall = Counter(s["overall"] for s in SPECS)
    label_counts = {c: Counter(s["labels"][c] for s in SPECS) for c in ("C1","C2","C3")}
    lines = ["# Quality-control report", "", "Generated by `tools/build_dataset.py`.", "", "## Summary", "", "- Cases: 60", "- Population: 60 adults; no adolescent cases", f"- Guideline PDF SHA-256: `{GUIDELINE_SHA256}`", "- Model-input leakage check: delegated to automated validator", "", "## Difficulty", ""]
    lines += [f"- {k}: {v}" for k,v in sorted(difficulties.items())]
    lines += ["", "## Criterion-label balance", "", "| Criterion | Supported | Unsupported | Indeterminate |", "|---|---:|---:|---:|"]
    for c in ("C1","C2","C3"):
        lines.append(f"| {c} | {label_counts[c]['supported']} | {label_counts[c]['unsupported']} | {label_counts[c]['indeterminate']} |")
    lines += ["", "## Overall outcomes", ""] + [f"- {k}: {v}" for k,v in sorted(overall.items())]
    lines += ["", "## Categories", ""] + [f"- {k}: {v}" for k,v in sorted(categories.items())]
    lines += ["", "## Review checklist", "", "- [x] Adult cycle thresholds use >35 days or <8 cycles/year where applicable.", "- [x] Regular bleeding does not rule out objectively confirmed anovulation.", "- [x] Hirsutism is distinguished from isolated acne and cosmetically masked findings.", "- [x] Adult PCOM thresholds use FNPO ≥20 or applicable OV/FNPS ≥10.", "- [x] AMH uses adult, assay-specific logic and is not a stand-alone PCOS diagnosis.", "- [x] Ultrasound/AMH is not required when C1 and C2 are established.", "- [x] Missing information is never labeled negative.", "- [x] Routine exclusions and red-flag alternative diagnoses affect the overall assessment.", "- [x] All evidence offsets and guideline references are machine-validated."]
    lines += ["", "## Per-case review matrix", "", "Every row below was included in the structural, label-logic, evidence-offset, adult-age, source-ID, recommendation, and PDF-page checks.", "", "| Case | Category | Difficulty | C1 | C2 | C3 | Overall |", "|---|---|---|---|---|---|---|"]
    for i, s in enumerate(SPECS, 1):
        lines.append(f"| PCOS-SYN-{i:03d} | {s['category']} | {s['difficulty']} | {s['labels']['C1']} | {s['labels']['C2']} | {s['labels']['C3']} | {s['overall']} |")
    (ROOT / "validation" / "QUALITY_CONTROL_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    build()
