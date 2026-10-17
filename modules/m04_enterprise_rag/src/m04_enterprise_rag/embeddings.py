"""Bi-encoder embedders behind a single Protocol.

* :class:`HashingEmbedder` - deterministic signed feature hashing over stemmed
  unigrams + bigrams. No downloads, no randomness, identical vectors on every
  machine. It is what the tests and the offline labs use.
* :class:`SentenceTransformerEmbedder` - a real dense bi-encoder (default
  ``BAAI/bge-small-en-v1.5``), imported lazily so the package works without
  ``sentence-transformers`` installed.
"""

from __future__ import annotations

import hashlib
import logging
import math
from collections import Counter
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from .errors import EmbeddingError, OptionalDependencyError
from .text_utils import bigrams, content_terms

logger = logging.getLogger(__name__)

FloatMatrix = NDArray[np.float32]
FloatVector = NDArray[np.float32]


@runtime_checkable
class Embedder(Protocol):
    """Anything that maps text to L2-normalised dense vectors."""

    @property
    def dimension(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> FloatMatrix: ...

    def embed_query(self, text: str) -> FloatVector: ...


def l2_normalize(matrix: NDArray[np.floating[Any]]) -> FloatMatrix:
    """Row-wise L2 normalisation that leaves all-zero rows at zero (no NaNs)."""
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return (arr / norms).astype(np.float32)


class HashingEmbedder:
    """Deterministic signed feature-hashing embedder.

    Each stemmed content term (and, optionally, each bigram of consecutive
    content terms) is hashed with BLAKE2b into one of ``dimension`` buckets with
    a +/-1 sign taken from a second hash bit. Signed hashing makes collisions
    cancel in expectation instead of inflating similarity. Term frequency is
    dampened with ``1 + log(tf)``.

    It captures lexical overlap only - no synonyms - which is exactly why the
    module also teaches HyDE and cross-encoder re-ranking.
    """

    def __init__(self, dimension: int = 1024, use_bigrams: bool = True, bigram_weight: float = 0.5) -> None:
        if dimension < 16:
            raise ValueError("dimension must be >= 16")
        self._dimension = dimension
        self._use_bigrams = use_bigrams
        self._bigram_weight = bigram_weight

    @property
    def dimension(self) -> int:
        return self._dimension

    def _bucket(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "big")
        sign = 1.0 if (value >> 63) & 1 else -1.0
        return value % self._dimension, sign

    def _vector(self, text: str) -> FloatVector:
        terms = content_terms(text)
        features: Counter[str] = Counter(terms)
        weights: dict[str, float] = {f: 1.0 for f in features}
        if self._use_bigrams:
            for a, b in bigrams(terms):
                key = f"{a}__{b}"
                features[key] += 1
                weights[key] = self._bigram_weight
        if not features:
            features["<empty>"] = 1
            weights["<empty>"] = 1.0
        vec = np.zeros(self._dimension, dtype=np.float32)
        for feature, tf in features.items():
            idx, sign = self._bucket(feature)
            vec[idx] += sign * weights[feature] * (1.0 + math.log(tf))
        return l2_normalize(vec)[0]

    def embed_documents(self, texts: Sequence[str]) -> FloatMatrix:
        if not texts:
            return np.zeros((0, self._dimension), dtype=np.float32)
        return np.vstack([self._vector(t) for t in texts]).astype(np.float32)

    def embed_query(self, text: str) -> FloatVector:
        return self._vector(text)


class SentenceTransformerEmbedder:
    """A real bi-encoder via ``sentence-transformers`` (lazy import).

    BGE models expect an instruction prefix on *queries only*; documents are
    embedded raw. Forgetting the asymmetry costs several points of recall.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        query_instruction: str = "Represent this sentence for searching relevant passages: ",
        batch_size: int = 32,
        device: str | None = None,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - exercised only without the dep
            raise OptionalDependencyError("sentence-transformers", "SentenceTransformerEmbedder") from exc
        try:
            self._model = SentenceTransformer(model_name, device=device)
        except Exception as exc:  # pragma: no cover - network/model errors
            raise EmbeddingError(f"could not load embedding model {model_name!r}: {exc}") from exc
        self._query_instruction = query_instruction
        self._batch_size = batch_size
        dim = self._model.get_sentence_embedding_dimension()
        if dim is None:  # pragma: no cover
            raise EmbeddingError(f"model {model_name!r} does not report an embedding dimension")
        self._dimension = int(dim)
        logger.info("loaded embedder %s (dim=%d)", model_name, self._dimension)

    @property
    def dimension(self) -> int:
        return self._dimension

    def _encode(self, texts: Sequence[str]) -> FloatMatrix:  # pragma: no cover - needs model
        vectors = self._model.encode(
            list(texts), batch_size=self._batch_size, normalize_embeddings=True, convert_to_numpy=True
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_documents(self, texts: Sequence[str]) -> FloatMatrix:  # pragma: no cover - needs model
        if not texts:
            return np.zeros((0, self._dimension), dtype=np.float32)
        return self._encode(texts)

    def embed_query(self, text: str) -> FloatVector:  # pragma: no cover - needs model
        return self._encode([self._query_instruction + text])[0]
