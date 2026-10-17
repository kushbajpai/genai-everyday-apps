"""Embedders behind a Protocol.

``HashingEmbedder`` is deterministic, dependency-free (numpy only) and fast
enough to embed a query in tens of microseconds, which is what makes the
sub-5ms lookup budget achievable without a model server. It is a *lexical*
embedder (feature hashing of words and character trigrams), so it captures
token overlap and morphology ("prefer" ~ "preferences") but not true
semantics ("car" !~ "automobile"). Swap in ``SentenceTransformerEmbedder``
(lazily imported) when you need semantic recall; the store records which
embedder produced each vector and re-embeds on mismatch.
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Sequence
from functools import lru_cache
from typing import Any, Protocol, runtime_checkable

import numpy as np

from .errors import EmbeddingError

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS: frozenset[str] = frozenset(
    """a an and are as at be but by do does did for from has have i i'm im in is it its me my
    of on or our so that the their them then there these they this to was we were what when
    where which who why will with you your about any can could should would please tell know
    remember again user""".split()
)


@runtime_checkable
class Embedder(Protocol):
    @property
    def embedder_id(self) -> str:
        """Stable identifier persisted next to every vector (model + version + dim)."""
        ...

    @property
    def dim(self) -> int: ...

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return a float32 array of shape (len(texts), dim) with L2-normalized rows."""
        ...


def _stem(word: str) -> str:
    """Tiny suffix stripper: enough to align 'preferences'/'prefer', 'hates'/'hate'.

    Deliberately conservative - a wrong stem merges unrelated words, a missed
    stem only loses some recall that character trigrams partly recover.
    """
    if len(word) <= 3:
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"  # allergies -> allergy, cities -> city
    if word.endswith(("sses", "xes", "zes", "ches", "shes")):
        return word[:-2]  # classes -> class, boxes -> box
    for suffix in ("ences", "ence", "ings", "ing"):
        if len(word) > len(suffix) + 2 and word.endswith(suffix):
            return word[: -len(suffix)]
    if word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]  # hates -> hate, prefers -> prefer
    return word


@lru_cache(maxsize=65_536)
def _hash_feature(feature: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, "little")
    sign = 1.0 if value & 1 else -1.0  # signed hashing keeps collisions unbiased
    return (value >> 1) % dim, sign


class HashingEmbedder:
    """Deterministic feature-hashing embedder (words + char trigrams)."""

    VERSION = "v1"

    def __init__(self, dim: int = 512, word_weight: float = 1.0, trigram_weight: float = 0.35) -> None:
        if dim < 16:
            raise ValueError("dim must be >= 16")
        self._dim = dim
        self._word_weight = word_weight
        self._trigram_weight = trigram_weight

    @property
    def embedder_id(self) -> str:
        return f"hashing-{self.VERSION}-{self._dim}"

    @property
    def dim(self) -> int:
        return self._dim

    def features(self, text: str) -> list[tuple[str, float]]:
        words = [
            _stem(w) for w in _TOKEN_RE.findall(text.lower()) if len(w) > 1 and w not in STOPWORDS
        ]
        feats: list[tuple[str, float]] = []
        for word in words:
            feats.append((f"w:{word}", self._word_weight))
            padded = f"^{word}$"
            for i in range(len(padded) - 2):
                feats.append((f"c:{padded[i : i + 3]}", self._trigram_weight))
        return feats

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for feature, weight in self.features(text):
                idx, sign = _hash_feature(feature, self._dim)
                out[row, idx] += sign * weight
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        np.divide(out, norms, out=out, where=norms > 0)
        return out


class SentenceTransformerEmbedder:
    """Semantic embedder using ``sentence-transformers`` (optional dependency).

    Imported lazily so the package (and its offline tests) never require
    torch. Expect ~5-20ms per query on CPU, which blows the 5ms lookup budget
    unless queries are embedded once per turn and cached.
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - depends on optional install
            raise EmbeddingError(
                "sentence-transformers is not installed; `pip install sentence-transformers` "
                "or use HashingEmbedder"
            ) from exc
        self._model: Any = SentenceTransformer(model_name)
        self._name = model_name
        self._dim = int(self._model.get_sentence_embedding_dimension())

    @property
    def embedder_id(self) -> str:
        return f"st-{self._name}-{self._dim}"

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: Sequence[str]) -> np.ndarray:  # pragma: no cover - optional path
        vectors = self._model.encode(list(texts), normalize_embeddings=True, convert_to_numpy=True)
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.shape != (len(texts), self._dim):
            raise EmbeddingError(f"unexpected embedding shape {arr.shape}")
        return arr
