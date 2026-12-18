"""Topic routing, citation grounding, source authority and missing-information behaviour."""
from dataclasses import replace

from pcos_agent.config import BGE_QUERY_INSTRUCTION, PRIMARY_GUIDELINE_ID
from pcos_agent.models import CriterionStatus
from pcos_agent.pipeline import run_assessment
from pcos_agent.retrieval import Retriever, make_quote

NORMAL_TESTS = "TSH is normal. Prolactin is normal. 17-OHP is normal. FSH is normal."


def failures(trace):
    return {f["validator"]: f["errors"] for f in trace.validation_failures}


def test_criteria_retrieve_only_primary_guideline(retriever):
    for criterion in ("C1", "C2", "C3"):
        citations = retriever.criterion_citations(criterion)
        assert citations
        assert {c.document_id for c in citations} == {PRIMARY_GUIDELINE_ID}
        assert all(c.source_type == "guideline" and c.authority == "authoritative" for c in citations)
        assert all(c.page in c.pages and c.chunk_id for c in citations)


def test_queries_use_bge_instruction(retriever, stub_encoder):
    retriever.criterion_citations("C1")
    assert stub_encoder.query_calls  # queries pass through encode_queries, which prefixes the instruction
    assert BGE_QUERY_INSTRUCTION.startswith("Represent this sentence")


def test_exclusion_routing_by_topic(retriever):
    exclusions = {"routine_tests": {"TSH": {"state": "missing"}, "prolactin": {"state": "normal"}}, "red_flags": []}
    guidance = retriever.exclusion_guidance(exclusions)
    assert set(guidance) == {"thyroid_disease"}
    block = guidance["thyroid_disease"]
    assert {c.document_id for c in block["guideline_citations"]} == {"thyroid-guideline"}
    assert [c.document_id for c in block["case_report_examples"]] == ["case-thyroid"]
    assert block["case_report_examples"][0].authority == "secondary_example"
    assert "not authority" in block["case_report_role"]


def test_no_guidance_when_exclusions_normal(retriever):
    routine = {t: {"state": "normal"} for t in ("TSH", "prolactin", "17-hydroxyprogesterone", "FSH")}
    assert retriever.exclusion_guidance({"routine_tests": routine, "red_flags": []}) == {}


def test_heldout_document_never_retrieved(retriever):
    hits = retriever.search("case_report", ("thyroid disease TSH",), 10, None)
    assert "heldout-case" not in {c.document_id for c in hits}


def test_end_to_end_trace_validates(retriever, test_settings):
    trace = run_assessment(
        "A 28-year-old has irregular cycles and hirsutism. " + NORMAL_TESTS, retriever, test_settings,
    )
    assert trace.schema_version == "2.0"
    assert failures(trace) == {}
    assert trace.overall_assessment["status"] == "pcos_criteria_met"
    assert trace.citation_checks and all(c["ok"] for c in trace.citation_checks)
    assert {s["document_id"] for s in trace.sources} == {PRIMARY_GUIDELINE_ID}
    assert trace.retrieval["method"] == "dense" and "lexical" not in str(trace.retrieval).lower()
    assert trace.exclusion_guidance == {}
    assert trace.to_dict()["assessments"]["C1"]["guideline_citations"][0]["pages"]


def test_citation_tampering_is_caught(retriever, test_settings):
    trace = run_assessment("Irregular cycles. TSH not measured.", retriever, test_settings)
    assert "thyroid_disease" in trace.exclusion_guidance
    original = trace.assessments["C1"].guideline_citations[0]
    for bad in (
        replace(original, quote=original.quote + " invented sentence"),
        replace(original, page=original.pages[-1] + 1),
        replace(original, chunk_id="missing:0000:abc"),
        replace(original, source_sha256="0" * 64),
    ):
        check = retriever.verify("assessments.C1", bad)
        assert not check["ok"], bad
    trace.assessments["C1"].guideline_citations[0] = replace(original, quote="Not in the source.")
    trace.citation_checks = [retriever.verify(loc, c) for loc, c in trace.all_citations()]
    from pcos_agent.validators import run_validators

    run_validators(trace)
    assert "citation_grounding" in failures(trace)


def test_case_report_cannot_be_criterion_authority(retriever, test_settings):
    from pcos_agent.validators import run_validators

    trace = run_assessment("Irregular cycles.", retriever, test_settings)
    case = retriever.search("case_report", ("thyroid",), 1, None)[0]
    trace.assessments["C2"].guideline_citations.append(case)
    trace.citation_checks = [retriever.verify(loc, c) for loc, c in trace.all_citations()]
    run_validators(trace)
    assert "source_routing" in failures(trace)


def test_literature_never_fills_missing_patient_findings(retriever, test_settings):
    # The primary guideline chunk says "Testosterone was elevated and TSH was normal";
    # the patient narrative says nothing about androgens, ultrasound or exclusions.
    trace = run_assessment("A 30-year-old reports irregular cycles.", retriever, test_settings)
    assert trace.assessments["C2"].status == CriterionStatus.INDETERMINATE
    assert trace.assessments["C3"].status == CriterionStatus.INDETERMINATE
    assert trace.assessments["C2"].patient_evidence == []
    assert any("androgen" in m for m in trace.assessments["C2"].missing_information)
    assert trace.exclusion_assessment["routine_tests"]["TSH"]["state"] == "missing"
    assert trace.overall_assessment["status"] == "indeterminate"
    assert failures(trace) == {}


def test_no_literature_inference_validator_detects_tampering(retriever, test_settings):
    from pcos_agent.validators import run_validators

    trace = run_assessment("A 30-year-old reports irregular cycles.", retriever, test_settings)
    trace.assessments["C2"].missing_information = []
    trace.exclusion_assessment["state"] = "adequate"
    run_validators(trace)
    assert "no_literature_inference" in failures(trace)


def test_make_quote_is_verbatim_prefix():
    text = "First sentence here. " * 60
    quote = make_quote(text)
    assert text.startswith(quote) and len(quote) <= 700 and quote.endswith(".")


def test_retriever_requires_matching_index(tmp_path, stub_encoder, test_settings):
    import pytest
    from conftest import ENTRIES, make_store, populate

    from pcos_agent.vectorstore import IndexMismatchError

    populate(make_store(tmp_path / "s", stub_encoder, fingerprint="old"), stub_encoder)
    with pytest.raises(IndexMismatchError):
        Retriever(make_store(tmp_path / "s", stub_encoder, fingerprint="new"), stub_encoder, ENTRIES, test_settings)


def test_reference_lists_are_never_retrieved(tmp_path, stub_encoder, test_settings):
    from conftest import ENTRIES, SYNTHETIC, make_store, populate

    # A bibliography entry that lexically matches the C1 query better than the rule itself.
    ref = (PRIMARY_GUIDELINE_ID, "12. Irregular menstrual cycles ovulatory dysfunction post menarche diagnosis PCOS. "
           "J Clin Endocrinol Metab 2019.", (251,), "References")
    store = populate(make_store(tmp_path / "s", stub_encoder), stub_encoder, chunks=SYNTHETIC + [ref], entries=ENTRIES)
    r = Retriever(store, stub_encoder, ENTRIES, replace(test_settings, retrieval_top_k=10))
    citations = r.criterion_citations("C1")
    assert citations and all(c.heading != "References" for c in citations)
    assert any(h.metadata["section"] == "references" for h in store.all_chunks("guideline"))


def test_section_backfill_without_reembedding(tmp_path, stub_encoder, test_settings):
    import pytest
    from conftest import ENTRIES, make_store, populate

    from pcos_agent.ingest import section_of

    store = populate(make_store(tmp_path / "s", stub_encoder), stub_encoder)
    collection = store.collection("guideline")
    got = collection.get(include=["metadatas", "embeddings"])
    legacy = [{k: v for k, v in m.items() if k != "section"} for m in got["metadatas"]]
    collection.update(ids=got["ids"], metadatas=legacy)  # simulate an index built before 'section'
    if store.missing_sections() == 0:  # Chroma merged rather than replaced: drop the key explicitly
        collection.update(ids=got["ids"], metadatas=[{**m, "section": None} for m in legacy])
    assert store.missing_sections() > 0
    with pytest.raises(RuntimeError, match="section metadata"):
        Retriever(store, stub_encoder, ENTRIES, test_settings)
    assert store.backfill_sections(lambda h: section_of(h.split(" > "))) == len(got["ids"])
    after = collection.get(include=["metadatas", "embeddings"])
    assert store.missing_sections() == 0
    assert (after["embeddings"] == got["embeddings"]).all()  # vectors untouched


def test_case_report_examples_come_from_distinct_reports(tmp_path, stub_encoder, test_settings):
    from conftest import ENTRIES, SYNTHETIC, make_store, populate

    extra = [("case-thyroid", f"Case: thyroid disease and TSH testing in menstrual irregularity, part {i}.", (i + 3,), "Case")
             for i in range(3)]
    store = populate(make_store(tmp_path / "s", stub_encoder), stub_encoder, chunks=SYNTHETIC + extra, entries=ENTRIES)
    r = Retriever(store, stub_encoder, ENTRIES, replace(test_settings, case_report_top_k=3))
    cases = r.exclusion_guidance({"routine_tests": {"TSH": {"state": "missing"}}, "red_flags": []})["thyroid_disease"]["case_report_examples"]
    assert [c.document_id for c in cases] == ["case-thyroid"]  # one report -> one example, not three chunks
