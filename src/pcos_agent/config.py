from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OFFICIAL_GUIDELINE_URL = (
    "https://www.monash.edu/__data/assets/pdf_file/0003/3379521/"
    "Evidence-Based-Guidelines-2023.pdf"
)
GUIDELINE_DOI = "10.26180/24003834.v1"
PRIMARY_GUIDELINE_ID = "monash-pcos-2023"

# Dense encoder: pinned to an exact Hugging Face commit so the index is reproducible.
ENCODER_NAME = "BAAI/bge-large-en-v1.5"
ENCODER_REVISION = "d4aa6901d3a41ba39fb536a557fa166f842b0e09"
# Retrieval instruction recommended by BAAI for short query -> passage retrieval.
# It is applied to queries only, never to passages.
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

# Reasoning model: MedGemma 27B instruction-tuned, Q4_K_M, as published in the Ollama library.
# The digest prefix is checked against the local Ollama server before every assessment.
LLM_MODEL = "medgemma:27b-it-q4_K_M"
LLM_MODEL_DIGEST_PREFIX = "58238ae38f99"

# Chunking configuration. Any change alters the index fingerprint and forces a rebuild.
CHUNK_MAX_TOKENS = 480  # below bge-large's 512-token limit, leaving room for the heading prefix
CHUNKER = "docling.HybridChunker"
INDEX_SCHEMA_VERSION = "1"

GUIDELINE_COLLECTION = "guidelines"
CASE_REPORT_COLLECTION = "case_reports"


def _default_local_root() -> Path:
    base = os.getenv("LOCALAPPDATA") or str(Path.home() / ".local" / "share")
    return Path(base) / "pcos-agent"


def _onedrive_roots() -> list[Path]:
    roots = []
    for var in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial"):
        value = os.getenv(var)
        if value:
            roots.append(Path(value).resolve())
    return roots


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def assert_private_store_path(path: Path) -> Path:
    """Reject vector-store locations inside the repository or a OneDrive-synced folder.

    The index holds verbatim copyrighted guideline text and is a derived artifact; it must
    not be committed, published, or cloud-synced alongside the repository.
    """
    resolved = path.expanduser().resolve()
    if _is_within(resolved, PROJECT_ROOT):
        raise ValueError(f"Vector store path {resolved} is inside the repository {PROJECT_ROOT}")
    for root in _onedrive_roots():
        if _is_within(resolved, root):
            raise ValueError(f"Vector store path {resolved} is inside OneDrive folder {root}")
    if "onedrive" in {part.lower() for part in resolved.parts}:
        raise ValueError(f"Vector store path {resolved} appears to be OneDrive-synced")
    return resolved


@dataclass(frozen=True)
class ChunkingConfig:
    chunker: str = CHUNKER
    max_tokens: int = CHUNK_MAX_TOKENS
    tokenizer: str = ENCODER_NAME
    merge_peers: bool = True
    do_ocr: bool = False
    do_table_structure: bool = True


@dataclass(frozen=True)
class EncoderConfig:
    name: str = ENCODER_NAME
    revision: str = ENCODER_REVISION
    query_instruction: str = BGE_QUERY_INSTRUCTION
    normalize: bool = True
    distance: str = "cosine"


def index_fingerprint(encoder: EncoderConfig, chunking: ChunkingConfig) -> str:
    """Stable hash of everything that changes vectors or chunk boundaries."""
    payload = {
        "schema": INDEX_SCHEMA_VERSION,
        "encoder": asdict(encoder),
        "chunking": asdict(chunking),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


@dataclass(frozen=True)
class Settings:
    data_dir: Path = PROJECT_ROOT / "data"
    manifest_path: Path = PROJECT_ROOT / "sources" / "manifest.json"
    store_dir: Path = field(default_factory=lambda: _default_local_root() / "chroma")
    cache_dir: Path = field(default_factory=lambda: _default_local_root() / "docling-cache")
    llm_base_url: str | None = None
    llm_model: str = LLM_MODEL
    llm_model_digest_prefix: str | None = LLM_MODEL_DIGEST_PREFIX
    llm_timeout_seconds: int = 600
    retrieval_top_k: int = 4
    exclusion_top_k: int = 2
    case_report_top_k: int = 2
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)

    @property
    def fingerprint(self) -> str:
        return index_fingerprint(self.encoder, self.chunking)

    @classmethod
    def from_env(cls) -> Settings:
        def _int(name: str, default: int) -> int:
            raw = os.getenv(name)
            if raw in (None, ""):
                return default
            try:
                return int(raw)
            except ValueError as exc:
                raise SystemExit(f"{name} must be an integer, got {raw!r}") from exc

        local = _default_local_root()
        digest = os.getenv("PCOS_LLM_MODEL_DIGEST", LLM_MODEL_DIGEST_PREFIX)
        return cls(
            data_dir=Path(os.getenv("PCOS_DATA_DIR", PROJECT_ROOT / "data")),
            manifest_path=Path(os.getenv("PCOS_MANIFEST", PROJECT_ROOT / "sources" / "manifest.json")),
            store_dir=Path(os.getenv("PCOS_CHROMA_PATH", local / "chroma")),
            cache_dir=Path(os.getenv("PCOS_CACHE_DIR", local / "docling-cache")),
            llm_base_url=os.getenv("PCOS_LLM_BASE_URL", "http://127.0.0.1:11434") or None,
            llm_model=os.getenv("PCOS_LLM_MODEL", LLM_MODEL),
            llm_model_digest_prefix=digest or None,
            llm_timeout_seconds=_int("PCOS_LLM_TIMEOUT", 600),
            retrieval_top_k=_int("PCOS_RETRIEVAL_TOP_K", 4),
            exclusion_top_k=_int("PCOS_EXCLUSION_TOP_K", 2),
            case_report_top_k=_int("PCOS_CASE_REPORT_TOP_K", 2),
        )
    