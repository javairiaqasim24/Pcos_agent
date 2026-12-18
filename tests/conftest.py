from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from pcos_agent.config import LLM_MODEL, LLM_MODEL_DIGEST_PREFIX, PRIMARY_GUIDELINE_ID, PROJECT_ROOT, EncoderConfig, Settings, index_fingerprint
from pcos_agent.ingest import section_of
from pcos_agent.sources import SourceEntry

DATA = PROJECT_ROOT / "data"
SMALL_CASE_PDF = DATA / "pdfs of case reports" / "case_reports" / "hyperprolactinemia" / "PMC3562590.pdf"


class StubEncoder:
    """Deterministic test double with the Encoder interface (hashed bag of words).

    Used only by fast unit tests of storage, routing and validation. Production retrieval
    uses BGEEncoder; tests marked `slow` exercise the real model.
    """

    def __init__(self, dimension: int = 64) -> None:
        self.config = EncoderConfig(name="test/stub-encoder", revision="0")
        self.dimension = dimension
        self.query_calls: list[str] = []

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dimension] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def encode_passages(self, texts):
        return [self._vector(t) for t in texts]

    def encode_queries(self, texts):
        self.query_calls += list(texts)
        return [self._vector(self.config.query_instruction + t) for t in texts]

    def describe(self):
        return {"name": self.config.name, "revision": self.config.revision, "dimension": self.dimension}


def entry(document_id, source_type="guideline", disease="pcos", split="index", sha=None, pages=300, **kw):
    return SourceEntry(
        document_id=document_id, title=f"Title of {document_id}", source_type=source_type,
        disease=disease, publisher="Test publisher", year=2023, version="v1",
        path=f"{document_id}.pdf", sha256=sha or hashlib.sha256(document_id.encode()).hexdigest(),
        license_status="copyright_unverified", split=split,
        authority="authoritative" if source_type == "guideline" else "secondary_example",
        pages=pages, **kw,
    )


# Synthetic chunks: (document_id, text, pages, heading). Text is invented for tests.
SYNTHETIC = [
    (PRIMARY_GUIDELINE_ID, "Irregular menstrual cycles are defined as < 21 or > 35 days more than three years post menarche.", (59,), "1.1 Irregular cycles"),
    (PRIMARY_GUIDELINE_ID, "Hirsutism assessment uses the modified Ferriman Gallwey score; biochemical hyperandrogenism uses free testosterone.", (60, 61), "1.2 Hyperandrogenism"),
    (PRIMARY_GUIDELINE_ID, "Follicle number per ovary >= 20 in at least one ovary is the ultrasound threshold for polycystic ovarian morphology. Serum AMH in adults.", (66,), "1.4 Ultrasound"),
    (PRIMARY_GUIDELINE_ID, "Testosterone was elevated and TSH was normal in the illustrative example population.", (70,), "Appendix"),
    ("thyroid-guideline", "Thyroid function testing with TSH identifies thyroid disease causing menstrual irregularity.", (5,), "TSH testing"),
    ("prolactin-guideline", "Evaluation of elevated serum prolactin and causes of hyperprolactinemia.", (3,), "Prolactin"),
    ("case-thyroid", "Case: a woman with menstrual irregularity was found to have thyroid disease on TSH testing.", (2,), "Case presentation"),
]
ENTRIES = [
    entry(PRIMARY_GUIDELINE_ID),
    entry("thyroid-guideline", disease="hypothyroidism"),
    entry("prolactin-guideline", disease="hyperprolactinemia"),
    entry("case-thyroid", source_type="case_report", disease="thyroid_disease", pmcid="PMC1"),
    entry("heldout-case", source_type="case_report", disease="thyroid_disease", split="heldout_eval", pmcid="PMC2"),
]


@pytest.fixture
def stub_encoder():
    return StubEncoder()


@pytest.fixture
def test_settings(tmp_path):
    return replace(
        Settings(), store_dir=tmp_path / "chroma", cache_dir=tmp_path / "cache",
        llm_base_url=None, retrieval_top_k=3, exclusion_top_k=2, case_report_top_k=1,
    )


def make_store(path: Path, encoder, fingerprint: str | None = None):
    from pcos_agent.vectorstore import VectorStore

    fp = fingerprint or index_fingerprint(encoder.config, Settings().chunking)
    return VectorStore(path, fp, encoder.describe())


def populate(store, encoder, chunks=SYNTHETIC, entries=ENTRIES):
    by_id = {e.document_id: e for e in entries}
    store.ensure_collections()
    grouped: dict[str, list] = {}
    for ordinal, (doc, text, pages, heading) in enumerate(chunks):
        grouped.setdefault(doc, []).append((ordinal, text, pages, heading))
    for doc, items in grouped.items():
        e = by_id[doc]
        ids = [f"{doc}:{o:04d}:{hashlib.sha256(t.encode()).hexdigest()[:12]}" for o, t, _, _ in items]
        metas = []
        for o, t, pages, heading in items:
            meta = e.citation_metadata()
            meta.update({"chunk_ordinal": o, "heading": heading, "page_start": min(pages),
                         "page_end": max(pages), "pages": ",".join(map(str, pages)),
                         "has_table": False, "item_labels": "text", "index_fingerprint": store.fingerprint,
                         "section": section_of([heading])})
            metas.append(meta)
        store.replace_document(e.source_type, doc, ids, [t for _, t, _, _ in items], metas,
                               encoder.encode_passages([f"{h}\n{t}" for _, t, _, h in items]))
    return store


@pytest.fixture
def synthetic_store(tmp_path, stub_encoder):
    return populate(make_store(tmp_path / "chroma", stub_encoder), stub_encoder)


@pytest.fixture
def retriever(synthetic_store, stub_encoder, test_settings):
    from pcos_agent.retrieval import Retriever

    return Retriever(synthetic_store, stub_encoder, ENTRIES, test_settings)


def require(path: Path):
    if not path.exists():
        pytest.skip(f"{path} not available")
    return path


def real_store_settings() -> Settings | None:
    settings = Settings.from_env()
    if not (settings.store_dir / "chroma.sqlite3").exists():
        return None
    return settings


def copy_pdf(src: Path, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    return dst


os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")


# -- fake Ollama server (real HTTP, so model/digest checks run as in production) ----------
DIGEST = LLM_MODEL_DIGEST_PREFIX + "0" * 52


class FakeOllama:
    def __init__(self, models, reply):
        self.models, self.reply, self.requests = models, reply, []
        self.paths: list[tuple[str, str]] = []  # (method, path) of every request
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, payload):
                body = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                outer.paths.append(("GET", self.path))
                self._send({"models": outer.models})

            def do_POST(self):
                outer.paths.append(("POST", self.path))
                outer.requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                self._send({"message": {"content": json.dumps(outer.reply)}})

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def close(self):
        self.server.shutdown()


@pytest.fixture
def ollama():
    servers = []

    def make(reply, models=None):
        server = FakeOllama(models if models is not None else [{"name": LLM_MODEL, "digest": DIGEST}], reply)
        servers.append(server)
        return server

    yield make
    for server in servers:
        server.close()
