"""Held-out evaluation cases must not be retrievable from the index."""
import hashlib

from conftest import ENTRIES, SYNTHETIC, entry, make_store, populate

from pcos_agent.leakage import check_leakage

EVAL_TEXT = (
    "A 24 year old woman presented with eighteen months of oligomenorrhea galactorrhea and headaches "
    "and magnetic resonance imaging revealed a sellar lesion compressing the optic chiasm with markedly "
    "raised prolactin that normalised after dopamine agonist therapy over the following six months"
)


def test_clean_index_passes(synthetic_store, tmp_path):
    report = check_leakage(synthetic_store, ENTRIES, tmp_path, [{"case_id": "e1", "narrative": EVAL_TEXT}])
    assert report["ok"], report["findings"]
    assert report["heldout_documents"] == ["heldout-case"]


def test_heldout_document_in_index_is_flagged(tmp_path, stub_encoder):
    store = populate(make_store(tmp_path / "s", stub_encoder), stub_encoder,
                     chunks=SYNTHETIC + [("heldout-case", "Held out case text.", (1,), "Case")])
    report = check_leakage(store, ENTRIES, tmp_path)
    assert not report["ok"]
    assert {f["check"] for f in report["findings"]} >= {"identity", "hash"}


def test_copied_case_text_is_flagged(tmp_path, stub_encoder):
    copy = entry("case-copy", source_type="case_report", disease="hyperprolactinemia", pmcid="PMC3")
    entries = ENTRIES + [copy]
    store = populate(make_store(tmp_path / "s", stub_encoder), stub_encoder,
                     chunks=SYNTHETIC + [("case-copy", "Report. " + EVAL_TEXT + " Discussion follows.", (2,), "Case")],
                     entries=entries)
    report = check_leakage(store, entries, tmp_path, [{"case_id": "e1", "narrative": EVAL_TEXT}])
    assert not report["ok"]
    assert any(f["check"] == "text" and f["indexed"] == "case-copy" for f in report["findings"])


def test_shared_identifier_is_flagged(synthetic_store, tmp_path):
    entries = ENTRIES + [entry("dup-index", source_type="case_report", disease="x", pmcid="PMC2",
                               sha=hashlib.sha256(b"other").hexdigest())]
    report = check_leakage(synthetic_store, entries, tmp_path)
    assert any(f["check"] == "ids" for f in report["findings"])


def test_boilerplate_shared_by_many_documents_is_ignored(tmp_path, stub_encoder):
    boiler = ("This is an open access article distributed under the terms of the Creative Commons "
              "Attribution License which permits unrestricted use distribution and reproduction in any medium")
    extra = [entry(f"case-b{i}", source_type="case_report", disease="x", pmcid=f"PMC9{i}") for i in range(3)]
    entries = ENTRIES + extra
    chunks = SYNTHETIC + [(e.document_id, f"Case {i}. {boiler}.", (1,), "Licence") for i, e in enumerate(extra)]
    store = populate(make_store(tmp_path / "s", stub_encoder), stub_encoder, chunks=chunks, entries=entries)
    report = check_leakage(store, entries, tmp_path, [{"case_id": "e", "narrative": f"New case. {boiler}."}])
    assert report["ok"], report["findings"]
