"""Vector-space primitives: dot product, L2 norm, cosine similarity, Euclidean distance.

Two implementations live side by side on purpose:

* ``py_*`` functions are pure Python over ``Sequence[float]``. They are the
  executable form of the formulas in the theory lesson and serve as a
  reference oracle in tests.
* The NumPy functions are what production code calls. They are vectorized,
  operate on ``float32`` / ``float64`` arrays and support the
  "one query vs. a whole matrix" shape that every vector index needs.

Zero-vector convention: cosine similarity is mathematically undefined when
either vector has zero norm. We define it as ``0.0`` (no evidence of
similarity) instead of raising or returning NaN, because a NaN that leaks
into a ranking silently corrupts ``argsort`` output.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

logger = logging.getLogger(__name__)

type FloatArray = NDArray[np.floating]

#: Norms below this are treated as zero. float32 has ~7 significant digits,
#: so anything this small is numerical noise rather than signal.
EPSILON: float = 1e-12


class VectorMathError(ValueError):
    """Raised for shape mismatches or non-finite input."""


# --------------------------------------------------------------------------
# Pure-Python reference implementations
# --------------------------------------------------------------------------


def _check_same_length(a: Sequence[float], b: Sequence[float]) -> None:
    if len(a) != len(b):
        raise VectorMathError(f"dimension mismatch: {len(a)} != {len(b)}")


def py_dot(a: Sequence[float], b: Sequence[float]) -> float:
    """Dot product: sum_i a_i * b_i."""
    _check_same_length(a, b)
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


def py_l2_norm(a: Sequence[float]) -> float:
    """Euclidean (L2) norm: sqrt(sum_i a_i^2)."""
    return math.sqrt(math.fsum(x * x for x in a))


def py_cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """cos(theta) = (a . b) / (||a|| * ||b||); 0.0 if either vector is zero."""
    _check_same_length(a, b)
    na, nb = py_l2_norm(a), py_l2_norm(b)
    if na < EPSILON or nb < EPSILON:
        return 0.0
    # Clamp: floating-point error can push the ratio to 1.0000000002.
    return max(-1.0, min(1.0, py_dot(a, b) / (na * nb)))


def py_euclidean_distance(a: Sequence[float], b: Sequence[float]) -> float:
    """||a - b||_2 = sqrt(sum_i (a_i - b_i)^2)."""
    _check_same_length(a, b)
    return math.sqrt(math.fsum((x - y) ** 2 for x, y in zip(a, b, strict=True)))


# --------------------------------------------------------------------------
# NumPy implementations
# --------------------------------------------------------------------------


def as_float_array(x: ArrayLike, *, dtype: type[np.floating] = np.float32) -> FloatArray:
    """Convert to a finite floating array or raise ``VectorMathError``."""
    arr = np.asarray(x, dtype=dtype)
    if not np.all(np.isfinite(arr)):
        raise VectorMathError("input contains NaN or infinity")
    return arr


def l2_norm(x: ArrayLike, axis: int = -1) -> FloatArray:
    """Row-wise L2 norm (``axis=-1``) of a vector or matrix."""
    arr = as_float_array(x)
    return np.sqrt(np.einsum("...i,...i->...", arr, arr, dtype=np.float64)).astype(arr.dtype)


def normalize(x: ArrayLike) -> FloatArray:
    """L2-normalize a vector or each row of a matrix.

    Zero rows stay zero (they are *not* divided by zero), so a degenerate
    embedding scores 0.0 against everything instead of producing NaN.
    """
    arr = as_float_array(x)
    norms = l2_norm(arr)
    safe = np.where(norms < EPSILON, 1.0, norms).astype(arr.dtype)
    out = arr / safe[..., np.newaxis] if arr.ndim > 1 else arr / safe
    return out.astype(arr.dtype, copy=False)


def dot(a: ArrayLike, b: ArrayLike) -> float:
    """Dot product of two 1-D vectors."""
    va, vb = as_float_array(a, dtype=np.float64), as_float_array(b, dtype=np.float64)
    if va.shape != vb.shape or va.ndim != 1:
        raise VectorMathError(f"expected two 1-D vectors of equal length, got {va.shape} and {vb.shape}")
    return float(va @ vb)


def cosine_similarity(a: ArrayLike, b: ArrayLike) -> float:
    """Cosine similarity of two 1-D vectors (0.0 if either is zero)."""
    va, vb = as_float_array(a, dtype=np.float64), as_float_array(b, dtype=np.float64)
    if va.shape != vb.shape or va.ndim != 1:
        raise VectorMathError(f"expected two 1-D vectors of equal length, got {va.shape} and {vb.shape}")
    na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
    if na < EPSILON or nb < EPSILON:
        return 0.0
    return float(np.clip((va @ vb) / (na * nb), -1.0, 1.0))


def euclidean_distance(a: ArrayLike, b: ArrayLike) -> float:
    """L2 distance of two 1-D vectors."""
    va, vb = as_float_array(a, dtype=np.float64), as_float_array(b, dtype=np.float64)
    if va.shape != vb.shape or va.ndim != 1:
        raise VectorMathError(f"expected two 1-D vectors of equal length, got {va.shape} and {vb.shape}")
    return float(np.linalg.norm(va - vb))


def cosine_similarity_matrix(query: ArrayLike, matrix: ArrayLike) -> FloatArray:
    """Cosine similarity of one query vector against every row of ``matrix``.

    Shape: ``query (d,)``, ``matrix (n, d)`` -> ``(n,)``. Zero rows score 0.0.
    """
    q = normalize(query)
    m = normalize(matrix)
    if m.ndim != 2 or q.ndim != 1 or m.shape[1] != q.shape[0]:
        raise VectorMathError(f"incompatible shapes: query {q.shape}, matrix {m.shape}")
    return np.clip(m @ q, -1.0, 1.0)


def squared_euclidean_matrix(query: ArrayLike, matrix: ArrayLike) -> FloatArray:
    """Squared L2 distance from ``query`` to each row, via the expansion

    ||x - q||^2 = ||x||^2 + ||q||^2 - 2 x.q

    which turns n subtractions of d-vectors into one matrix-vector product.
    Clamped at 0 because cancellation can yield tiny negatives.
    """
    q = as_float_array(query)
    m = as_float_array(matrix)
    if m.ndim != 2 or q.ndim != 1 or m.shape[1] != q.shape[0]:
        raise VectorMathError(f"incompatible shapes: query {q.shape}, matrix {m.shape}")
    row_sq = np.einsum("ij,ij->i", m, m)
    d2 = row_sq + float(q @ q) - 2.0 * (m @ q)
    return np.maximum(d2, 0.0)


def matvec(matrix: NDArray[np.float32], vector: NDArray[np.float32]) -> NDArray[np.float32]:
    """Row-wise dot products ``matrix @ vector`` without multi-threaded BLAS.

    ``matrix @ vector`` dispatches to BLAS ``sgemv``, which OpenBLAS/MKL run on
    every core. For a single query that is a few hundred microseconds of work, and
    on a busy host (other services, parallel test workers) the thread hand-off
    *oversubscribes* the CPU: we measured a 10k x 1024 mat-vec go from 0.5 ms
    to 8 ms under load. ``np.vecdot`` is a SIMD ufunc that runs on the calling
    thread only: ~1.7 ms in both conditions. Predictable tail latency beats a
    faster best case, and request-level parallelism belongs to the web server.
    """
    return np.vecdot(matrix, vector)


def top_k_indices(scores: NDArray[np.floating], k: int, *, largest: bool = True) -> NDArray[np.intp]:
    """Indices of the ``k`` best scores, sorted best-first, in O(n + k log k).

    ``np.argpartition`` does an introselect (O(n)) to find the k best in
    arbitrary order; only those k are then fully sorted. A full ``argsort``
    is O(n log n) and dominates latency once n reaches the tens of thousands.
    Ties inside the selected set are broken by ascending index so results are
    deterministic.
    """
    n = scores.shape[0]
    if k <= 0 or n == 0:
        return np.empty(0, dtype=np.intp)
    keyed = -scores if largest else scores
    if k >= n:
        candidates = np.arange(n)
    else:
        candidates = np.argpartition(keyed, k - 1)[:k]
    # lexsort: last key is primary -> sort by score, then by index.
    order = np.lexsort((candidates, keyed[candidates]))
    return candidates[order]
