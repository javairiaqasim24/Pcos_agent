"""Versioned source manifest for guidelines and case reports.

The manifest is metadata only (no copyrighted text) and is safe to commit. Each entry names
one unmodified PDF on disk, its SHA-256, and whether it is indexed, held out for evaluation,
or excluded (with a reason). Ingestion refuses any PDF whose bytes no longer match the
manifest hash.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .config import GUIDELINE_DOI, OFFICIAL_GUIDELINE_URL, PRIMARY_GUIDELINE_ID

MANIFEST_SCHEMA = "1.0"
SPLITS = ("index", "heldout_eval", "excluded")
SOURCE_TYPES = ("guideline", "case_report")
AUTHORITY = {"guideline": "authoritative", "case_report": "secondary_example"}

GUIDELINE_DIR = "PCOS_DIFFERENTIAL_GUIDELINE_PDFS"
CASE_REPORT_DIR = "pdfs of case reports"
CASE_REPORT_CSV = f"{CASE_REPORT_DIR}/case_reports/sources.csv"


@dataclass
class SourceEntry:
    document_id: str
    title: str
    source_type: str
    disease: str
    publisher: str
    year: int | None
    version: str
    path: str
    sha256: str
    license_status: str
    split: str = "index"
    authority: str = "authoritative"
    url: str | None = None
    doi: str | None = None
    pmid: str | None = None
    pmcid: str | None = None
    pages: int | None = None
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def citation_metadata(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "title": self.title,
            "source_type": self.source_type,
            "disease": self.disease,
            "publisher": self.publisher,
            "year": self.year,
            "version": self.version,
            "url": self.url or "",
            "doi": self.doi or "",
            "pmid": self.pmid or "",
            "pmcid": self.pmcid or "",
            "source_sha256": self.sha256,
            "authority": self.authority,
        }


# Curated metadata for the guideline PDFs in data/. Keys are paths relative to data/.
# license_status vocabulary:
#   publisher_terms_stated  - terms are printed in the PDF (see notes)
#   copyright_unverified    - publisher copyright; open-access status not verified; local use only
#   open_access_cc_*        - Creative Commons licence recorded by the source
GUIDELINES: dict[str, dict[str, Any]] = {
    "pcos-guideline-2023.pdf": dict(
        document_id=PRIMARY_GUIDELINE_ID,
        title=(
            "International Evidence-based Guideline for the Assessment and Management of "
            "Polycystic Ovary Syndrome 2023 (reissued as polyendocrine metabolic ovarian "
            "syndrome, PMOS)"
        ),
        disease="pcos",
        publisher="Monash University / CRE WHiRL with ASRM, Endocrine Society, ESE and ESHRE",
        year=2023,
        version=(
            "February 2023 current version (4th edition after 2011, 2015, 2018); "
            "2026 reissue with PMOS terminology, PDF created 2026-06-11; recommendations and "
            "diagnostic criteria unchanged"
        ),
        url=OFFICIAL_GUIDELINE_URL,
        doi=GUIDELINE_DOI,
        license_status="publisher_terms_stated",
        notes=(
            "Copyright Monash University; PDF permits download/print for personal, "
            "non-commercial use. ISBN 978-0-6458209-0-4. The DOI printed on PDF page 6, "
            "10.26180/23625288.v1, is the Technical Report, not the guideline."
        ),
        extra={"technical_report_doi": "10.26180/23625288.v1", "isbn": "978-0-6458209-0-4"},
    ),
    f"{GUIDELINE_DIR}/ASRM_Amenorrhea_Evaluation_2024.pdf": dict(
        document_id="asrm-amenorrhea-2024",
        title="Current evaluation of amenorrhea: a committee opinion",
        disease="amenorrhea_evaluation",
        publisher="American Society for Reproductive Medicine Practice Committee",
        year=2024, version="Fertil Steril 2024", doi="10.1016/j.fertnstert.2024.02.001",
        license_status="copyright_unverified",
    ),
    f"{GUIDELINE_DIR}/ASRM_Premature_Ovarian_Insufficiency_2024.pdf": dict(
        document_id="eshre-asrm-poi-2024",
        title="Evidence-based guideline: Premature Ovarian Insufficiency",
        disease="primary_ovarian_insufficiency",
        publisher="ESHRE, ASRM, CRE WHiRL and IMS Guideline Group on POI",
        year=2024, version="Fertil Steril 2024", doi="10.1016/j.fertnstert.2024.11.007",
        license_status="copyright_unverified",
    ),
    f"{GUIDELINE_DIR}/ATA_AACE_Hypothyroidism_2012.pdf": dict(
        document_id="ata-aace-hypothyroidism-2012",
        title="Clinical Practice Guidelines for Hypothyroidism in Adults",
        disease="hypothyroidism",
        publisher="American Association of Clinical Endocrinologists and American Thyroid Association",
        year=2012, version="Endocr Pract 2012;18(6):988-1028", doi="10.4158/EP12280.GL",
        license_status="copyright_unverified",
        notes="DOI from the journal record; it is not printed on the first two PDF pages.",
    ),
    f"{GUIDELINE_DIR}/ATA_Hyperthyroidism_2016.pdf": dict(
        document_id="ata-hyperthyroidism-2016",
        title=(
            "2016 American Thyroid Association Guidelines for Diagnosis and Management of "
            "Hyperthyroidism and Other Causes of Thyrotoxicosis"
        ),
        disease="hyperthyroidism",
        publisher="American Thyroid Association",
        year=2016, version="Thyroid 2016", doi="10.1089/thy.2016.0229",
        license_status="copyright_unverified",
    ),
    f"{GUIDELINE_DIR}/Endocrine_CAH_2018.pdf": dict(
        document_id="endo-cah-2018",
        title=(
            "Congenital Adrenal Hyperplasia Due to Steroid 21-Hydroxylase Deficiency: "
            "An Endocrine Society Clinical Practice Guideline"
        ),
        disease="congenital_adrenal_hyperplasia",
        publisher="Endocrine Society",
        year=2018, version="J Clin Endocrinol Metab 2018", doi="10.1210/jc.2018-01865",
        license_status="copyright_unverified",
    ),
    f"{GUIDELINE_DIR}/Endocrine_Functional_Hypothalamic_Amenorrhea_2017.pdf": dict(
        document_id="endo-fha-2017",
        title="Functional Hypothalamic Amenorrhea: An Endocrine Society Clinical Practice Guideline",
        disease="functional_hypothalamic_amenorrhea",
        publisher="Endocrine Society",
        year=2017, version="J Clin Endocrinol Metab 2017", doi="10.1210/jc.2017-00131",
        license_status="copyright_unverified",
    ),
    f"{GUIDELINE_DIR}/Endocrine_Hirsutism_2018.pdf": dict(
        document_id="endo-hirsutism-2018",
        title=(
            "Evaluation and Treatment of Hirsutism in Premenopausal Women: "
            "An Endocrine Society Clinical Practice Guideline"
        ),
        disease="hirsutism",
        publisher="Endocrine Society",
        year=2018, version="J Clin Endocrinol Metab 2018", doi="10.1210/jc.2018-00241",
        license_status="copyright_unverified",
    ),
    f"{GUIDELINE_DIR}/Endocrine_Hyperprolactinemia_2011.pdf": dict(
        document_id="endo-hyperprolactinemia-2011",
        title="Diagnosis and Treatment of Hyperprolactinemia: An Endocrine Society Clinical Practice Guideline",
        disease="hyperprolactinemia",
        publisher="Endocrine Society",
        year=2011, version="J Clin Endocrinol Metab 2011", doi="10.1210/jc.2010-1692",
        license_status="copyright_unverified",
    ),
    f"{GUIDELINE_DIR}/jcem1526.pdf": dict(
        document_id="endo-cushing-diagnosis-2008",
        title="The Diagnosis of Cushing's Syndrome: An Endocrine Society Clinical Practice Guideline",
        disease="cushing_syndrome",
        publisher="Endocrine Society",
        year=2008, version="J Clin Endocrinol Metab 2008", doi="10.1210/jc.2008-0125",
        license_status="copyright_unverified",
        notes="Filename jcem1526.pdf identified from the PDF title page.",
    ),
    f"{GUIDELINE_DIR}/Lancet_Cushings_Disease_Consensus_2021.pdf": dict(
        document_id="pituitary-society-cushings-disease-2021",
        title="Consensus on diagnosis and management of Cushing's disease: a guideline update",
        disease="cushing_syndrome",
        publisher="Pituitary Society (Lancet Diabetes & Endocrinology)",
        year=2021, version="Lancet Diabetes Endocrinol 2021", doi="10.1016/S2213-8587(21)00235-7",
        license_status="copyright_unverified",
        extra={"document_kind": "consensus_statement"},
    ),
    f"{GUIDELINE_DIR}/Nature_Prolactinoma_Consensus_2023.pdf": dict(
        document_id="pituitary-society-prolactinoma-2023",
        title=(
            "Diagnosis and management of prolactin-secreting pituitary adenomas: "
            "a Pituitary Society international Consensus Statement"
        ),
        disease="hyperprolactinemia",
        publisher="Pituitary Society (Nature Reviews Endocrinology)",
        year=2023, version="Nat Rev Endocrinol 2023;19:722-740", doi="10.1038/s41574-023-00886-5",
        license_status="copyright_unverified",
        extra={"document_kind": "consensus_statement"},
    ),
    f"{GUIDELINE_DIR}/SfE_Androgen_Excess_2025.pdf": dict(
        document_id="sfe-androgen-excess-2025",
        title="Society for Endocrinology Clinical Practice Guideline for the Evaluation of Androgen Excess in Women",
        disease="androgen_excess",
        publisher="Society for Endocrinology",
        year=2025, version="Clin Endocrinol 2025 (Edinburgh Research Explorer copy)",
        doi="10.1111/cen.15265",
        license_status="copyright_unverified",
    ),
}

# Top-level case reports in data/pdfs of case reports/ are not listed in sources.csv. They
# are one per differential diagnosis and are kept out of the index as the held-out set for
# LLM evaluation. Change split here (and rebuild) to index them instead.
HELDOUT_CASE_REPORT_RE = re.compile(r"^(?P<disease>[a-z_]+)_(?P<pmcid>PMC\d+)\.pdf$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _pdf_pages(path: Path) -> int | None:
    try:
        from pypdf import PdfReader

        return len(PdfReader(path).pages)
    except Exception:  # noqa: BLE001 - page count is advisory metadata
        return None


def _rel(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def build_manifest(data_dir: Path) -> dict[str, Any]:
    """Scan data_dir and produce a manifest from curated metadata, sources.csv and hashes."""
    entries: list[SourceEntry] = []
    seen_paths: set[str] = set()

    for rel, meta in GUIDELINES.items():
        path = data_dir / rel
        if not path.exists():
            continue
        seen_paths.add(rel)
        meta = dict(meta)
        entries.append(SourceEntry(
            source_type="guideline", path=rel, sha256=sha256_file(path), pages=_pdf_pages(path),
            authority=AUTHORITY["guideline"], **meta,
        ))

    for path in sorted((data_dir / GUIDELINE_DIR).glob("*.pdf")) if (data_dir / GUIDELINE_DIR).exists() else []:
        rel = _rel(path, data_dir)
        if rel in seen_paths:
            continue
        seen_paths.add(rel)
        entries.append(SourceEntry(
            document_id=f"unreviewed-{path.stem.lower()}", title=path.stem, source_type="guideline",
            disease="unknown", publisher="unknown", year=None, version="unknown", path=rel,
            sha256=sha256_file(path), license_status="copyright_unverified", split="excluded",
            pages=_pdf_pages(path), notes="Excluded: no curated metadata. Add it to sources.GUIDELINES.",
        ))

    csv_path = data_dir / CASE_REPORT_CSV
    if csv_path.exists():
        base = csv_path.parent
        with csv_path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                path = base / row["group"] / f"{row['pmcid']}.pdf"
                rel = _rel(path, data_dir)
                seen_paths.add(rel)
                version_match = re.search(r"/(PMC\d+)\.(\d+)/", row.get("pdf_url", ""))
                split, notes = "index", ""
                if not path.exists():
                    split, notes = "excluded", "Excluded: PDF listed in sources.csv is missing."
                    actual = row["sha256"]
                else:
                    actual = sha256_file(path)
                    if actual != row["sha256"]:
                        split = "excluded"
                        notes = f"Excluded: SHA-256 differs from sources.csv ({row['sha256'][:12]})."
                license_code = row.get("license_code", "").strip()
                gaps = [field for field in ("journal", "year") if not row.get(field, "").strip()]
                if gaps:
                    notes = (notes + " " if notes else "") + f"Missing in sources.csv: {', '.join(gaps)}."
                entries.append(SourceEntry(
                    document_id=f"case-{row['pmcid'].lower()}",
                    title=row["title"].strip(),
                    source_type="case_report",
                    disease=row["group"],
                    publisher=row["journal"].strip() or "unknown",
                    year=int(row["year"]) if row.get("year", "").isdigit() else None,
                    version=f"PMC OA v{version_match.group(2)}" if version_match else "PMC OA",
                    path=rel, sha256=actual,
                    license_status=("open_access_" + license_code.lower().replace(" ", "_").replace("-", "_"))
                    if license_code else "copyright_unverified",
                    split=split, authority=AUTHORITY["case_report"],
                    url=row.get("article_url") or None, doi=row.get("doi") or None,
                    pmid=row.get("pmid") or None, pmcid=row["pmcid"],
                    pages=int(row["pages"]) if row.get("pages", "").isdigit() else None,
                    notes=notes,
                ))

    loose_dir = data_dir / CASE_REPORT_DIR
    for path in sorted(loose_dir.glob("*.pdf")) if loose_dir.exists() else []:
        rel = _rel(path, data_dir)
        if rel in seen_paths:
            continue
        seen_paths.add(rel)
        match = HELDOUT_CASE_REPORT_RE.match(path.name)
        pmcid = match.group("pmcid") if match else None
        entries.append(SourceEntry(
            document_id=f"heldout-{(pmcid or path.stem).lower()}",
            title=f"Held-out case report {pmcid or path.stem} (metadata not curated)",
            source_type="case_report",
            disease=match.group("disease") if match else "unknown",
            publisher="unknown", year=None, version="unknown", path=rel, sha256=sha256_file(path),
            license_status="copyright_unverified", split="heldout_eval",
            authority=AUTHORITY["case_report"], pmcid=pmcid,
            url=f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/" if pmcid else None,
            pages=_pdf_pages(path),
            notes="Not in sources.csv; reserved for held-out LLM evaluation and never indexed.",
        ))

    entries.sort(key=lambda e: (SOURCE_TYPES.index(e.source_type), e.document_id))
    _check_unique(entries)
    body = [asdict(e) for e in entries]
    content_hash = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16]
    return {
        "manifest_schema": MANIFEST_SCHEMA,
        "manifest_version": content_hash,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "data_dir_note": "Paths are relative to the configured data directory (PCOS_DATA_DIR).",
        "entries": body,
    }


def _check_unique(entries: list[SourceEntry]) -> None:
    for attr in ("document_id", "sha256"):
        values = [getattr(e, attr) for e in entries]
        duplicates = {v for v in values if values.count(v) > 1}
        if duplicates:
            raise ValueError(f"Duplicate {attr} in manifest: {sorted(duplicates)}")


def write_manifest(manifest: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_manifest(path: Path) -> list[SourceEntry]:
    if not path.exists():
        raise FileNotFoundError(f"Source manifest not found: {path}. Run: pcos-agent manifest")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("manifest_schema") != MANIFEST_SCHEMA:
        raise ValueError(f"Unsupported manifest schema {payload.get('manifest_schema')}")
    entries = [SourceEntry(**item) for item in payload["entries"]]
    for entry in entries:
        if entry.source_type not in SOURCE_TYPES:
            raise ValueError(f"{entry.document_id}: invalid source_type {entry.source_type}")
        if entry.split not in SPLITS:
            raise ValueError(f"{entry.document_id}: invalid split {entry.split}")
    _check_unique(entries)
    return entries


def verify_source(entry: SourceEntry, data_dir: Path) -> Path:
    """Return the PDF path after confirming its bytes still match the manifest."""
    path = data_dir / entry.path
    if not path.exists():
        raise FileNotFoundError(f"{entry.document_id}: {path} not found")
    actual = sha256_file(path)
    if actual != entry.sha256:
        raise ValueError(
            f"{entry.document_id}: SHA-256 {actual[:12]} differs from manifest {entry.sha256[:12]}; "
            "the PDF changed. Review it and regenerate the manifest."
        )
    return path


def download_guideline(destination: Path, url: str = OFFICIAL_GUIDELINE_URL) -> tuple[Path, str]:
    """Download the official guideline without ever overwriting a different existing copy."""
    request = urllib.request.Request(url, headers={"User-Agent": "pcos-clinical-agent/0.2"})
    with urllib.request.urlopen(request, timeout=120) as response:
        data = response.read()
    if not data.startswith(b"%PDF"):
        raise ValueError("Downloaded content is not a PDF")
    digest = hashlib.sha256(data).hexdigest()
    if destination.exists():
        if sha256_file(destination) == digest:
            return destination, digest
        destination = destination.with_name(f"{destination.stem}-{digest[:12]}{destination.suffix}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(data)
    return destination, digest
