"""Dense encoder for retrieval: BAAI/bge-large-en-v1.5 via sentence-transformers.

Embeddings are always computed here and passed to Chroma explicitly; Chroma's default
embedding model is never used (collections are created with embedding_function=None).
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from .config import EncoderConfig


class Encoder(Protocol):
    config: EncoderConfig
    dimension: int

    def encode_passages(self, texts: Sequence[str]) -> list[list[float]]: ...

    def encode_queries(self, texts: Sequence[str]) -> list[list[float]]: ...

    def describe(self) -> dict: ...


@dataclass
class BGEEncoder:
    """bge-large-en-v1.5, pinned revision, L2-normalised, instruction on queries only."""

    config: EncoderConfig
    device: str | None = None
    cache_folder: str | None = None
    batch_size: int = 8

    def __post_init__(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise RuntimeError("Install sentence-transformers to use the dense encoder") from exc
        self._model = SentenceTransformer(
            self.config.name,
            revision=self.config.revision,
            device=self.device,
            cache_folder=self.cache_folder,
        )
        get_dimension = getattr(self._model, "get_embedding_dimension", None) or \
            self._model.get_sentence_embedding_dimension  # renamed in sentence-transformers 5.x
        self.dimension = int(get_dimension())
        self.max_seq_length = int(self._model.max_seq_length)

    def _encode(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self._model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=self.config.normalize,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 64,
        )
        return vectors.astype("float32").tolist()

    def encode_passages(self, texts: Sequence[str]) -> list[list[float]]:
        return self._encode(texts)

    def encode_queries(self, texts: Sequence[str]) -> list[list[float]]:
        return self._encode([self.config.query_instruction + text for text in texts])

    def tokenizer(self):
        return self._model.tokenizer

    def describe(self) -> dict:
        return {
            "name": self.config.name,
            "revision": self.config.revision,
            "dimension": self.dimension,
            "max_seq_length": self.max_seq_length,
            "normalized": self.config.normalize,
            "query_instruction": self.config.query_instruction,
            "distance": self.config.distance,
            "library": "sentence-transformers",
        }
