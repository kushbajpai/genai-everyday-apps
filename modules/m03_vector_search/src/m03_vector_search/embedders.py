"""Embedding providers behind a single ``Embedder`` protocol.

Anthropic does not ship an embeddings endpoint, so this module defines the
seam every retrieval component depends on and three implementations:

* :class:`HashingEmbedder` -- deterministic, dependency-free (NumPy only),
  offline. Feature-hashes word unigrams, word bigrams and character n-grams
  into a fixed-width signed vector, applies sublinear TF and (optionally)
  corpus-fitted IDF, then L2-normalizes. Used by tests and labs.
* :class:`SentenceTransformerEmbedder` -- local neural model
  (``sentence-transformers``), imported lazily.
* :class:`VoyageEmbedder` -- cloud provider (Voyage AI REST API via ``httpx``),
  imported lazily, key from ``VOYAGE_API_KEY``.

Contract shared by all embedders: ``embed_documents`` returns a C-contiguous
``float32`` matrix of shape ``(n, dim)`` with L2-normalized rows (zero rows
allowed for empty text); ``embed_query`` returns a ``(dim,)`` vector.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
from collections.abc import Sequence
from functools import lru_cache
from itertools import pairwise
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from .text import tokenize
from .vector_math import normalize

if TYPE_CHECKING:  # pragma: no cover - typing only
    import httpx

logger = logging.getLogger(__name__)

type Float32Array = NDArray[np.float32]


class EmbeddingError(RuntimeError):
    """Raised when an embedding provider fails or is misconfigured."""


@runtime_checkable
class Embedder(Protocol):
    """Anything that turns text into fixed-width, L2-normalized float32 vectors."""

    @property
    def dim(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> Float32Array: ...

    def embed_query(self, text: str) -> Float32Array: ...


@runtime_checkable
class FittableEmbedder(Embedder, Protocol):
    """An embedder that learns corpus statistics (e.g. IDF) before use."""

    def fit(self, texts: Sequence[str]) -> None: ...


# --------------------------------------------------------------------------
# Deterministic local embedder
# --------------------------------------------------------------------------


def _stable_hash(feature: str) -> int:
    """64-bit hash that is stable across processes.

    Python's built-in ``hash(str)`` is salted per process (PYTHONHASHSEED), so
    an index built in one process would be garbage in the next. BLAKE2b is in
    the standard library and fast for short strings.
    """
    return int.from_bytes(hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest(), "little")


class HashingEmbedder:
    """Feature-hashing embedder: word + char n-grams, sublinear TF, hashed IDF.

    Pipeline for one text::

        tokens -> features {w:tok, b:tok1_tok2, c:<tok>-trigram..5-gram}
               -> bucket = h(feature) mod dim, sign = top bit of h
               -> value  = sign * feature_weight * (1 + ln tf)
               -> * idf[bucket]           (only after fit())
               -> L2 normalize

    The signed hash makes collisions cancel in expectation instead of always
    adding (Weinberger et al., 2009). Character n-grams give robustness to
    typos and morphology ("postgres" ~ "postgress", "timeout" ~ "timeouts"),
    which is the closest a dependency-free model gets to "semantic" behaviour.
    It does NOT know synonyms: "OOM" and "out of memory" share no n-grams.
    """

    def __init__(
        self,
        dim: int = 1024,
        *,
        char_ngram_range: tuple[int, int] = (3, 5),
        word_weight: float = 1.0,
        bigram_weight: float = 0.5,
        char_weight: float = 0.5,
    ) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        lo, hi = char_ngram_range
        if not 1 <= lo <= hi:
            raise ValueError("char_ngram_range must satisfy 1 <= lo <= hi")
        self._dim = dim
        self._ngram_range = (lo, hi)
        self._word_weight = word_weight
        self._bigram_weight = bigram_weight
        self._char_weight = char_weight
        self._idf: Float32Array | None = None
        # Per-instance cache: token -> (bucket indices, signed weights).
        self._token_features = lru_cache(maxsize=200_000)(self._compute_token_features)

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def is_fitted(self) -> bool:
        return self._idf is not None

    def _bucket(self, feature: str) -> tuple[int, float]:
        h = _stable_hash(feature)
        return h % self._dim, (1.0 if (h >> 63) & 1 else -1.0)

    def _compute_token_features(self, token: str) -> tuple[NDArray[np.intp], NDArray[np.float32]]:
        idx: list[int] = []
        val: list[float] = []
        b, s = self._bucket("w:" + token)
        idx.append(b)
        val.append(s * self._word_weight)
        padded = f"<{token}>"
        lo, hi = self._ngram_range
        grams = [padded[i : i + n] for n in range(lo, hi + 1) for i in range(len(padded) - n + 1)]
        if grams:
            # Split char weight across a token's grams so long tokens don't dominate.
            per_gram = self._char_weight / math.sqrt(len(grams))
            for g in grams:
                b, s = self._bucket("c:" + g)
                idx.append(b)
                val.append(s * per_gram)
        return np.asarray(idx, dtype=np.intp), np.asarray(val, dtype=np.float32)

    def _raw_vector(self, text: str) -> Float32Array:
        tokens = tokenize(text)
        vec = np.zeros(self._dim, dtype=np.float32)
        if not tokens:
            return vec
        counts: dict[str, int] = {}
        for t in tokens:
            counts[t] = counts.get(t, 0) + 1
        for tok, tf in counts.items():
            idx, val = self._token_features(tok)
            np.add.at(vec, idx, val * (1.0 + math.log(tf)))
        for t1, t2 in pairwise(tokens):
            b, s = self._bucket(f"b:{t1}_{t2}")
            vec[b] += s * self._bigram_weight
        return vec

    def fit(self, texts: Sequence[str]) -> None:
        """Learn a per-bucket IDF: idf_j = ln((N + 1) / (df_j + 1)) + 1."""
        n = len(texts)
        if n == 0:
            raise ValueError("cannot fit on an empty corpus")
        df = np.zeros(self._dim, dtype=np.float64)
        for text in texts:
            df += self._raw_vector(text) != 0.0
        self._idf = (np.log((n + 1.0) / (df + 1.0)) + 1.0).astype(np.float32)
        logger.info("HashingEmbedder fitted on %d texts (dim=%d)", n, self._dim)

    def _embed_one(self, text: str) -> Float32Array:
        vec = self._raw_vector(text)
        if self._idf is not None:
            vec *= self._idf
        return normalize(vec)

    def embed_documents(self, texts: Sequence[str]) -> Float32Array:
        out = np.empty((len(texts), self._dim), dtype=np.float32)
        for i, text in enumerate(texts):
            out[i] = self._embed_one(text)
        return out

    def embed_query(self, text: str) -> Float32Array:
        return self._embed_one(text)


# --------------------------------------------------------------------------
# Optional real embedders (lazy imports, never required for tests)
# --------------------------------------------------------------------------


class SentenceTransformerEmbedder:
    """Local neural embedder via ``sentence-transformers`` (lazy import).

    ``pip install sentence-transformers``. The default model is small
    (384-d, ~90 MB) and runs acceptably on CPU.
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", *, batch_size: int = 64) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbeddingError(
                "SentenceTransformerEmbedder requires 'sentence-transformers' "
                "(pip install sentence-transformers)"
            ) from exc
        self._model: Any = SentenceTransformer(model_name)
        self._batch_size = batch_size
        dim = self._model.get_sentence_embedding_dimension()
        if not isinstance(dim, int):
            raise EmbeddingError(f"model {model_name!r} did not report an embedding dimension")
        self._dim = dim
        logger.info("Loaded sentence-transformers model %s (dim=%d)", model_name, dim)

    @property
    def dim(self) -> int:
        return self._dim

    def embed_documents(self, texts: Sequence[str]) -> Float32Array:
        if not texts:
            return np.empty((0, self._dim), dtype=np.float32)
        vecs = self._model.encode(
            list(texts), batch_size=self._batch_size, normalize_embeddings=True, convert_to_numpy=True
        )
        return np.ascontiguousarray(vecs, dtype=np.float32)

    def embed_query(self, text: str) -> Float32Array:
        return self.embed_documents([text])[0]


class VoyageEmbedder:
    """Cloud embedder for the Voyage AI REST API (``httpx`` imported lazily).

    Voyage distinguishes ``input_type="document"`` from ``"query"``; asymmetric
    retrieval models embed the two differently, so the protocol keeps
    ``embed_documents`` and ``embed_query`` separate.
    """

    API_URL = "https://api.voyageai.com/v1/embeddings"
    MAX_BATCH = 128

    def __init__(
        self,
        model: str = "voyage-3.5",
        *,
        dim: int = 1024,
        api_key: str | None = None,
        timeout_s: float = 30.0,
        max_retries: int = 3,
        client: httpx.Client | None = None,
    ) -> None:
        try:
            import httpx
        except ImportError as exc:
            raise EmbeddingError("VoyageEmbedder requires 'httpx' (pip install httpx)") from exc
        key = api_key or os.environ.get("VOYAGE_API_KEY")
        if not key:
            raise EmbeddingError("VOYAGE_API_KEY is not set")
        self._httpx = httpx
        self._model = model
        self._dim = dim
        self._max_retries = max_retries
        self._client = client or httpx.Client(timeout=timeout_s)
        self._headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    @property
    def dim(self) -> int:
        return self._dim

    def _post(self, texts: list[str], input_type: str) -> Float32Array:
        payload = {"input": texts, "model": self._model, "input_type": input_type, "output_dimension": self._dim}
        last_exc: Exception | None = None
        for attempt in range(1, self._max_retries + 1):
            try:
                resp = self._client.post(self.API_URL, json=payload, headers=self._headers)
            except self._httpx.TransportError as exc:
                last_exc = exc
                logger.warning("Voyage transport error (attempt %d/%d): %s", attempt, self._max_retries, exc)
                continue
            if resp.status_code == 429 or resp.status_code >= 500:
                last_exc = EmbeddingError(f"Voyage HTTP {resp.status_code}: {resp.text[:200]}")
                logger.warning("Voyage retryable status %d (attempt %d)", resp.status_code, attempt)
                continue
            if resp.status_code != 200:
                raise EmbeddingError(f"Voyage HTTP {resp.status_code}: {resp.text[:200]}")
            data = resp.json().get("data")
            if not isinstance(data, list) or len(data) != len(texts):
                raise EmbeddingError("Voyage response has unexpected shape")
            rows = sorted(data, key=lambda d: int(d["index"]))
            mat = np.asarray([r["embedding"] for r in rows], dtype=np.float32)
            if mat.shape != (len(texts), self._dim):
                raise EmbeddingError(f"expected shape {(len(texts), self._dim)}, got {mat.shape}")
            return normalize(mat)
        raise EmbeddingError(f"Voyage request failed after {self._max_retries} attempts") from last_exc

    def embed_documents(self, texts: Sequence[str]) -> Float32Array:
        if not texts:
            return np.empty((0, self._dim), dtype=np.float32)
        step = self.MAX_BATCH
        chunks = [self._post(list(texts[i : i + step]), "document") for i in range(0, len(texts), step)]
        return np.ascontiguousarray(np.vstack(chunks), dtype=np.float32)

    def embed_query(self, text: str) -> Float32Array:
        return self._post([text], "query")[0]
