"""Rules added after the held-out baseline. Wording here is deliberately unlike the eval narratives."""
from pcos_agent.exclusions import assess_exclusions
from pcos_agent.extraction import extract_evidence, is_adolescent
from pcos_agent.labs import find_labs
from pcos_agent.models import CriterionStatus
from pcos_agent.reasoning import status_from_evidence

S, U, I = CriterionStatus.SUPPORTED, CriterionStatus.UNSUPPORTED, CriterionStatus.INDETERMINATE


def statuses(text):
    evidence = extract_evidence(text)
    return {c: status_from_evidence(c, [e for e in evidence if e.criterion == c])[0] for c in ("C1", "C2", "C3")}


def routine(text):
    return {k: v["state"] for k, v in assess_exclusions(text)["routine_tests"].items()}


def flags(text):
    return {f["kind"] for f in assess_exclusions(text)["red_flags"]}


# --- lab values against printed reference ranges ---------------------------------------------

def test_lab_value_compared_with_printed_range():
    (lab,) = find_labs("Serum prolactin 88 ng/mL (reference 4-23).", "prolactin")
    assert lab.state == "high" and (lab.low, lab.high) == (4.0, 23.0)
    assert find_labs("TSH 2.2 mU/L (normal range 0.3-4.5)", "TSH")[0].state == "normal"
    assert find_labs("free T4 7 pmol/L (reference 10-20)", "free T4")[0].state == "low"
    assert find_labs("TSH >150 mU/L (reference 0.3-4.5)", "TSH")[0].state == "high"


def test_list_does_not_borrow_another_analytes_number():
    assert find_labs("TSH, prolactin, 17-OHP and FSH were all normal.", "TSH") == []
    assert routine("TSH, prolactin, 17-OHP and FSH were all normal.") == dict.fromkeys(routine("x"), "normal")


def test_fixed_cutoffs_only_without_printed_range():
    assert routine("FSH was 41 IU/L on two occasions.")["FSH"] == "abnormal"
    assert routine("FSH was 6 IU/L.")["FSH"] == "unclear"
    assert routine("Prolactin 31 ng/mL.")["prolactin"] == "abnormal"
    assert routine("Prolactin 31 ng/mL (reference 5-35).")["prolactin"] == "normal"


def test_each_test_reads_its_own_qualifier():
    states = routine("Bloods showed a raised LH, a normal prolactin of 9 ng/mL and normal TSH.")
    assert states["prolactin"] == "normal" and states["TSH"] == "normal"
    assert routine("17-OHP is high-normal.")["17-hydroxyprogesterone"] == "normal"


def test_out_of_range_free_t4_means_thyroid_not_excluded():
    assert routine("TSH 1.1 mU/L (reference 0.4-4.0) with free T4 6.0 pmol/L (reference 10-22).")["TSH"] == "abnormal"


# --- red flags ------------------------------------------------------------------------------

def test_virilisation_mass_and_galactorrhoea():
    assert "virilization" in flags("Examination shows clitoromegaly and frontal acne.")
    assert "ovarian_or_adrenal_mass" in flags("A palpable pelvic mass is felt on bimanual examination.")
    assert "galactorrhea" in flags("Expressible galactorrhoea is present bilaterally.")


def test_negated_lists_do_not_raise_flags():
    assert flags("There is no clitoromegaly, galactorrhoea, moon face or buffalo hump.") == set()
    assert flags("She denies voice deepening.") == set()


def test_marked_testosterone_uses_printed_upper_limit():
    assert "marked_androgen_elevation" in flags("Total testosterone 6.1 nmol/L (reference 0.3-2.4).")
    assert "marked_androgen_elevation" not in flags("Total testosterone 3.0 nmol/L (reference 0.3-2.4).")


def test_cortisol_and_cushing_cluster():
    assert "cortisol_excess" in flags("Late-night salivary cortisol 14 nmol/L (reference 0-4).") or \
        "cortisol_excess" in flags("Elevated urinary cortisol on two collections.")
    assert "cushing_feature_cluster" in flags("She has violaceous striae and a blood pressure of 162/98 mmHg.")
    assert "cushing_feature_cluster" not in flags("Blood pressure 162/98 mmHg.")


def test_hypothalamic_cluster():
    text = "A competitive cyclist with anorexia nervosa in remission; LH 0.9 IU/L (reference 2-12)."
    assert "hypothalamic_feature_cluster" in flags(text)
    assert "hypothalamic_feature_cluster" not in flags("A competitive cyclist with irregular cycles.")


def test_cluster_flag_quotes_each_feature_not_the_text_between():
    filler = "She works as an accountant and lives with her partner and two cats. "
    text = f"A competitive cyclist reports amenorrhoea. {filler * 5}She had anorexia nervosa at 16."
    (flag,) = [f for f in assess_exclusions(text)["red_flags"] if f["kind"] == "hypothalamic_feature_cluster"]
    assert len(flag["features"]) == 2
    for feature in flag["features"]:
        assert text[feature["start"]:feature["end"]] == feature["text"]
        assert "accountant" not in feature["text"]
    assert "accountant" not in flag["text"]
    assert {f["text"] for f in flag["features"]} == {"competitive cyclist", "anorexia nervosa"}


# --- audit wording names the limit actually used ----------------------------------------------

def test_basis_names_fixed_cutoff_when_no_range_is_printed():
    (mention,) = assess_exclusions("Prolactin 46.10 ng/mL.")["routine_tests"]["prolactin"]["evidence"]
    assert mention["state"] == "abnormal"
    assert "printed reference" not in mention["basis"]
    assert mention["basis"] == "high vs fixed cut-off >25 ng/mL (no reference range printed)"


def test_basis_names_printed_range_when_given():
    (mention,) = assess_exclusions("Prolactin 46.10 ng/mL (reference 4-23).")["routine_tests"]["prolactin"]["evidence"]
    assert mention["basis"] == "high vs printed reference 4-23"
    (lab,) = find_labs("prolactin 12 ng/mL (reference <25)", "prolactin")
    assert lab.reference == "printed" and lab.basis == "normal vs printed reference <25"


# --- criteria -------------------------------------------------------------------------------

def test_past_regular_cycles_do_not_refute_current_dysfunction():
    assert statuses("A 30-year-old's cycles were regular until age 26; she now has oligomenorrhoea.")["C1"] == S
    assert statuses("Her periods were regular in her teens, then became infrequent.")["C1"] == S
    assert statuses("A 30-year-old's cycles are regular every 28 days.")["C1"] == U


def test_new_cycle_and_absence_phrasings():
    assert statuses("Cycles of 30 to 90 days.")["C1"] == S
    assert statuses("Bleeding at 45-70 day intervals.")["C1"] == S
    assert statuses("Cycles of 26 to 30 days.")["C1"] == U
    assert statuses("She has had no menses for eight months.")["C1"] == S


def test_hair_and_androgen_phrasings():
    assert statuses("Dark coarse hair on the chin and chest.")["C2"] == S
    assert statuses("No hirsutism. Androgen levels were normal.")["C2"] == U
    assert statuses("Testosterone 3.9 nmol/L (reference 0.3-2.4).")["C2"] == S


def test_follicle_count_with_descriptors():
    assert statuses("A 29-year-old: 24 antral follicles measuring 2-9 mm in the left ovary.")["C3"] == S


def test_adolescent_pcom_is_not_used():
    assert is_adolescent("A 16-year-old girl.")
    assert is_adolescent("A 19-year-old; menarche was at 13.")
    assert not is_adolescent("A 24-year-old; menarche at age 12.")
    assert statuses("A 15-year-old with polycystic ovaries on ultrasound.")["C3"] == I


# --- no over-calling on typical PCOS ---------------------------------------------------------

def test_typical_pcos_with_numeric_labs_still_meets_criteria():
    from pcos_agent.exclusions import derive_overall_assessment
    from pcos_agent.models import CriterionAssessment

    text = (
        "A 27-year-old has cycles every 45 to 90 days since menarche and hirsutism with an mFG score of 12. "
        "Total testosterone 2.9 nmol/L (reference 0.3-2.4). TSH 1.9 mU/L (reference 0.4-4.0), "
        "prolactin 12 ng/mL (reference 5-25), 17-OHP 1.1 nmol/L (reference 0.5-6.0) and "
        "FSH 5.2 IU/L (reference 3-10). Blood pressure 118/72 mmHg."
    )
    evidence = extract_evidence(text)
    exclusions = assess_exclusions(text)
    assert exclusions["state"] == "adequate" and exclusions["red_flags"] == []
    assessments = {
        c: CriterionAssessment(c, c, status_from_evidence(c, [e for e in evidence if e.criterion == c])[0], "")
        for c in ("C1", "C2", "C3")
    }
    assert derive_overall_assessment(assessments, exclusions, evidence)["status"] == "pcos_criteria_met"
