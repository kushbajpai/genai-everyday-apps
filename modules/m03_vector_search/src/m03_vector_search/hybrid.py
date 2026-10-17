"""``HybridSearchEngine``: BM25 + dense cosine retrieval fused with RRF.

Query path (all vectorized, no per-document Python loops)::

    query ──► tokenize ──► BM25 CSC scatter-add ──► scores_sparse (n,)
      │                                              │ argpartition top-C
      │                                              ▼
      │                                        sparse ranks 1..C
      └──► embed_query ──► E @ q  (n,d)·(d,) ──► scores_dense (n,)
                                                     │ argpartition top-C
                                                     ▼
                                               dense ranks 1..C
    fused = zeros(n)
    fused[sparse_idx] += w_s / (k + rank)          # RRF, vectorized
    fused[dense_idx]  += w_d / (k + rank)
    argpartition(fused, top_k) ──► SearchHit list

C (``candidate_pool``) bounds how deep each retriever's list is: RRF on
the full n-length rankings would let thousands of irrelevant tail documents
accumulate score; production systems fuse the top 50-200 of each list.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .bm25 import BM25Index, BM25Params
from .embedders import Embedder, FittableEmbedder
from .vector_math import EPSILON, matvec, top_k_indices

logger = logging.getLogger(__name__)


class Document(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str = Field(min_length=1)
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class HybridSearchConfig(BaseModel):
    """Tunable knobs, validated once at construction."""

    model_config = ConfigDict(frozen=True)

    rrf_k: float = Field(default=60.0, ge=0.0, description="RRF rank constant k")
    candidate_pool: int = Field(default=100, ge=1, description="top-C taken from each retriever before fusion")
    sparse_weight: float = Field(default=1.0, ge=0.0)
    dense_weight: float = Field(default=1.0, ge=0.0)
    min_dense_score: float = Field(
        default=0.0, ge=-1.0, le=1.0, description="dense candidates must have cosine strictly above this"
    )
    bm25: BM25Params = Field(default_factory=BM25Params)

    @model_validator(mode="after")
    def _some_weight(self) -> HybridSearchConfig:
        if self.sparse_weight == 0.0 and self.dense_weight == 0.0:
            raise ValueError("at least one of sparse_weight / dense_weight must be > 0")
        return self


class SearchHit(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    score: float = Field(description="fused RRF score")
    rank: int = Field(ge=1)
    sparse_rank: int | None = None
    dense_rank: int | None = None
    sparse_score: float | None = None
    dense_score: float | None = None
    text: str


class EngineNotIndexedError(RuntimeError):
    """Raised when searching before ``index()`` was called."""


class HybridSearchEngine:
    """Production hybrid retriever over an in-memory corpus."""

    def __init__(self, embedder: Embedder, config: HybridSearchConfig | None = None) -> None:
        if not isinstance(embedder, Embedder):
            raise TypeError("embedder must implement the Embedder protocol")
        self.embedder = embedder
        self.config = config or HybridSearchConfig()
        self._docs: list[Document] = []
        self._bm25: BM25Index | None = None
        self._embeddings: NDArray[np.float32] = np.empty((0, embedder.dim), dtype=np.float32)
        self._rank_weights_cache: dict[tuple[float, int], NDArray[np.float32]] = {}

    # ------------------------------------------------------------------ build
    def index(self, documents: Sequence[Document]) -> None:
        """(Re)build both indexes. Replaces any previous corpus."""
        ids = [d.id for d in documents]
        if len(set(ids)) != len(ids):
            raise ValueError("document ids must be unique")
        texts = [d.text for d in documents]
        t0 = time.perf_counter()
        if isinstance(self.embedder, FittableEmbedder) and texts:
            self.embedder.fit(texts)
        emb = self.embedder.embed_documents(texts) if texts else np.empty((0, self.embedder.dim), np.float32)
        if emb.shape != (len(texts), self.embedder.dim):
            raise ValueError(f"embedder returned shape {emb.shape}, expected {(len(texts), self.embedder.dim)}")
        # Re-normalize defensively: a provider that forgets to normalize would
        # silently turn cosine into dot product and bias toward long documents.
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        emb = np.where(norms > EPSILON, emb / np.maximum(norms, EPSILON), 0.0)
        embeddings = np.ascontiguousarray(emb, dtype=np.float32)
        bm25 = BM25Index(texts, self.config.bm25)
        # Swap all three together: a failure above leaves the old corpus intact.
        self._embeddings, self._bm25, self._docs = embeddings, bm25, list(documents)
        logger.info("indexed %d documents in %.2fs", len(texts), time.perf_counter() - t0)

    def __len__(self) -> int:
        return len(self._docs)

    def _require_index(self) -> BM25Index:
        if self._bm25 is None:
            raise EngineNotIndexedError("call index() before searching")
        return self._bm25

    # --------------------------------------------------------- per-retriever
    def sparse_scores(self, query: str) -> NDArray[np.float32]:
        return self._require_index().score(query)

    def dense_scores(self, query: str) -> NDArray[np.float32] | None:
        """Cosine scores, or None if the query embeds to the zero vector."""
        self._require_index()
        q = np.asarray(self.embedder.embed_query(query), dtype=np.float32)
        norm = float(np.linalg.norm(q))
        if norm < EPSILON:
            return None
        return matvec(self._embeddings, q / norm)

    def _ranked(self, scores: NDArray[np.float32] | None, threshold: float) -> NDArray[np.intp]:
        """Top-C indices with score strictly above ``threshold``, best-first."""
        if scores is None or scores.size == 0:
            return np.empty(0, dtype=np.intp)
        top = top_k_indices(scores, self.config.candidate_pool)
        return top[scores[top] > threshold]

    def search_sparse(self, query: str, top_k: int = 10) -> list[SearchHit]:
        return self._single(query, top_k, which="sparse")

    def search_dense(self, query: str, top_k: int = 10) -> list[SearchHit]:
        return self._single(query, top_k, which="dense")

    def _single(self, query: str, top_k: int, *, which: str) -> list[SearchHit]:
        if not query.strip() or top_k <= 0:
            return []
        if which == "sparse":
            scores = self.sparse_scores(query)
            idx = self._ranked(scores, 0.0)[:top_k]
        else:
            dense = self.dense_scores(query)
            if dense is None:
                return []
            scores = dense
            idx = self._ranked(scores, self.config.min_dense_score)[:top_k]
        hits: list[SearchHit] = []
        for r, i in enumerate(idx, start=1):
            s = float(scores[i])
            hits.append(
                SearchHit(
                    id=self._docs[i].id,
                    score=s,
                    rank=r,
                    sparse_rank=r if which == "sparse" else None,
                    dense_rank=r if which == "dense" else None,
                    sparse_score=s if which == "sparse" else None,
                    dense_score=s if which == "dense" else None,
                    text=self._docs[i].text,
                )
            )
        return hits

    # ---------------------------------------------------------------- hybrid
    def _rrf_weights(self, k: float, n: int) -> NDArray[np.float32]:
        """1 / (k + rank) for rank = 1..n, cached per (k, n)."""
        key = (k, n)
        cached = self._rank_weights_cache.get(key)
        if cached is None:
            cached = (1.0 / (k + np.arange(1, n + 1, dtype=np.float64))).astype(np.float32)
            self._rank_weights_cache[key] = cached
        return cached

    def search(
        self,
        query: str,
        top_k: int = 10,
        *,
        rrf_k: float | None = None,
        weights: Mapping[str, float] | None = None,
    ) -> list[SearchHit]:
        """Hybrid search: BM25 + dense candidates fused with RRF.

        Args:
            query: free-text query; empty/whitespace returns ``[]``.
            top_k: number of fused results.
            rrf_k: per-call override of the RRF constant (default: config).
            weights: optional {"sparse": w, "dense": w} per-call override.
        """
        bm25 = self._require_index()
        if top_k <= 0 or not query.strip() or bm25.n_docs == 0:
            return []
        k = self.config.rrf_k if rrf_k is None else float(rrf_k)
        if k < 0:
            raise ValueError("rrf_k must be >= 0")
        w_sparse = float((weights or {}).get("sparse", self.config.sparse_weight))
        w_dense = float((weights or {}).get("dense", self.config.dense_weight))
        if w_sparse < 0 or w_dense < 0:
            raise ValueError("weights must be non-negative")

        sparse = bm25.score(query) if w_sparse > 0 else None
        dense = self.dense_scores(query) if w_dense > 0 else None
        sparse_idx = self._ranked(sparse, 0.0)
        dense_idx = self._ranked(dense, self.config.min_dense_score)
        if sparse_idx.size == 0 and dense_idx.size == 0:
            return []

        n = bm25.n_docs
        fused = np.zeros(n, dtype=np.float32)
        sparse_rank = np.zeros(n, dtype=np.int32)  # 0 = absent
        dense_rank = np.zeros(n, dtype=np.int32)
        if sparse_idx.size:
            fused[sparse_idx] += w_sparse * self._rrf_weights(k, sparse_idx.size)
            sparse_rank[sparse_idx] = np.arange(1, sparse_idx.size + 1)
        if dense_idx.size:
            fused[dense_idx] += w_dense * self._rrf_weights(k, dense_idx.size)
            dense_rank[dense_idx] = np.arange(1, dense_idx.size + 1)

        candidates = np.union1d(sparse_idx, dense_idx)
        # Tie-break exactly like reciprocal_rank_fusion: score, #lists, best rank,
        # then first-seen order (sparse list first, then dense-only documents).
        n_lists = (sparse_rank[candidates] > 0).astype(np.int32) + (dense_rank[candidates] > 0)
        big = np.int32(np.iinfo(np.int32).max)
        best = np.minimum(
            np.where(sparse_rank[candidates] > 0, sparse_rank[candidates], big),
            np.where(dense_rank[candidates] > 0, dense_rank[candidates], big),
        )
        first_seen = np.where(
            sparse_rank[candidates] > 0, sparse_rank[candidates], sparse_idx.size + dense_rank[candidates]
        )
        order = np.lexsort((first_seen, best, -n_lists, -fused[candidates]))[:top_k]

        hits: list[SearchHit] = []
        for r, i in enumerate(candidates[order], start=1):
            sr, dr = int(sparse_rank[i]), int(dense_rank[i])
            hits.append(
                SearchHit(
                    id=self._docs[i].id,
                    score=float(fused[i]),
                    rank=r,
                    sparse_rank=sr or None,
                    dense_rank=dr or None,
                    sparse_score=float(sparse[i]) if sr and sparse is not None else None,
                    dense_score=float(dense[i]) if dr and dense is not None else None,
                    text=self._docs[i].text,
                )
            )
        return hits
