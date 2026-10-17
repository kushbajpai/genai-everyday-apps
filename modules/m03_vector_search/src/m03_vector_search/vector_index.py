"""In-memory exact (brute-force) vector index on a contiguous NumPy matrix.

Why brute force? For n <= ~1e5-1e6 vectors a single float32 matrix-vector
product is memory-bandwidth bound and runs in milliseconds, has perfect
recall, zero tuning knobs and zero infrastructure. ANN structures (HNSW, IVF)
trade recall for sub-linear time and only pay off beyond that scale.

Storage layout::

    _matrix : float32[capacity, dim]   rows [0, size) are live, C-contiguous
    _ids    : list[str]                row -> external id
    _row_of : dict[str, int]           external id -> row

Capacity doubles on overflow (amortized O(1) appends) instead of
``np.vstack`` per insert, which would be O(n) per call and O(n^2) overall.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from enum import StrEnum

import numpy as np
from numpy.typing import ArrayLike, NDArray
from pydantic import BaseModel, ConfigDict

from .vector_math import VectorMathError, as_float_array, matvec, normalize, top_k_indices

logger = logging.getLogger(__name__)


class Metric(StrEnum):
    COSINE = "cosine"  # vectors normalized at insert; score = dot of unit vectors
    DOT = "dot"  # raw inner product; magnitude matters
    L2 = "l2"  # Euclidean distance; returned score is the *negative* distance


class VectorHit(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    score: float


class InMemoryVectorIndex:
    """Exact top-k search over cosine, dot-product or L2 metrics."""

    def __init__(self, dim: int, metric: Metric | str = Metric.COSINE, initial_capacity: int = 1024) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim
        self.metric = Metric(metric)
        self._matrix = np.zeros((max(1, initial_capacity), dim), dtype=np.float32)
        self._sq_norms = np.zeros(max(1, initial_capacity), dtype=np.float32)
        self._ids: list[str] = []
        self._row_of: dict[str, int] = {}

    def __len__(self) -> int:
        return len(self._ids)

    @property
    def matrix(self) -> NDArray[np.float32]:
        """Read-only view of the live rows."""
        view = self._matrix[: len(self._ids)]
        view.flags.writeable = False
        return view

    def _ensure_capacity(self, extra: int) -> None:
        needed = len(self._ids) + extra
        cap = self._matrix.shape[0]
        if needed <= cap:
            return
        new_cap = max(needed, cap * 2)
        grown = np.zeros((new_cap, self.dim), dtype=np.float32)
        grown[: len(self._ids)] = self._matrix[: len(self._ids)]
        self._matrix = grown
        sq = np.zeros(new_cap, dtype=np.float32)
        sq[: len(self._ids)] = self._sq_norms[: len(self._ids)]
        self._sq_norms = sq
        logger.debug("vector index grown to capacity %d", new_cap)

    def add(self, ids: Sequence[str], vectors: ArrayLike) -> None:
        """Insert vectors; ids must be new and unique. Atomic: validates first."""
        mat = as_float_array(vectors)
        if mat.ndim == 1:
            mat = mat[np.newaxis, :]
        if mat.ndim != 2 or mat.shape[1] != self.dim:
            raise VectorMathError(f"expected shape (n, {self.dim}), got {mat.shape}")
        if mat.shape[0] != len(ids):
            raise ValueError(f"{len(ids)} ids for {mat.shape[0]} vectors")
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate ids in batch")
        clash = [i for i in ids if i in self._row_of]
        if clash:
            raise ValueError(f"ids already indexed: {clash[:5]}")
        if self.metric is Metric.COSINE:
            mat = normalize(mat)
        self._ensure_capacity(len(ids))
        start = len(self._ids)
        self._matrix[start : start + len(ids)] = mat
        self._sq_norms[start : start + len(ids)] = np.einsum("ij,ij->i", mat, mat)
        for offset, doc_id in enumerate(ids):
            self._row_of[doc_id] = start + offset
        self._ids.extend(ids)

    def scores(self, query: ArrayLike) -> NDArray[np.float32]:
        """Higher-is-better score of ``query`` against every live row."""
        q = as_float_array(query)
        if q.shape != (self.dim,):
            raise VectorMathError(f"query must have shape ({self.dim},), got {q.shape}")
        live = self._matrix[: len(self._ids)]
        if self.metric is Metric.COSINE:
            return matvec(live, normalize(q))
        if self.metric is Metric.DOT:
            return matvec(live, q)
        d2 = self._sq_norms[: len(self._ids)] + float(q @ q) - 2.0 * matvec(live, q)
        return -np.sqrt(np.maximum(d2, 0.0))

    def search(self, query: ArrayLike, k: int = 10) -> list[VectorHit]:
        """Exact top-k. For L2 the hit score is ``-distance`` (higher is better)."""
        if k <= 0 or not self._ids:
            return []
        s = self.scores(query)
        return [VectorHit(id=self._ids[i], score=float(s[i])) for i in top_k_indices(s, k)]
