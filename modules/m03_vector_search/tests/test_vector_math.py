"""Mathematical correctness of the vector primitives."""

from __future__ import annotations

import math

import numpy as np
import pytest

from m03_vector_search import (
    VectorMathError,
    cosine_similarity,
    cosine_similarity_matrix,
    dot,
    euclidean_distance,
    l2_norm,
    matvec,
    normalize,
    py_cosine_similarity,
    py_dot,
    py_euclidean_distance,
    py_l2_norm,
    squared_euclidean_matrix,
    top_k_indices,
)


def test_known_values() -> None:
    assert py_l2_norm([3.0, 4.0]) == 5.0
    assert float(l2_norm(np.array([3.0, 4.0]))) == pytest.approx(5.0)
    assert py_dot([1, 2, 3], [4, 5, 6]) == 32.0
    expected = 32.0 / (math.sqrt(14.0) * math.sqrt(77.0))
    assert py_cosine_similarity([1, 2, 3], [4, 5, 6]) == pytest.approx(expected)
    assert cosine_similarity([1, 2, 3], [4, 5, 6]) == pytest.approx(expected)
    assert cosine_similarity([1, 0], [0, 1]) == 0.0
    assert cosine_similarity([1, 0], [-1, 0]) == pytest.approx(-1.0)
    assert euclidean_distance([0, 0], [3, 4]) == pytest.approx(5.0)


def test_python_and_numpy_agree() -> None:
    rng = np.random.default_rng(0)
    for _ in range(50):
        a, b = rng.normal(size=16), rng.normal(size=16)
        assert dot(a, b) == pytest.approx(py_dot(a.tolist(), b.tolist()), rel=1e-9)
        assert cosine_similarity(a, b) == pytest.approx(py_cosine_similarity(a.tolist(), b.tolist()), rel=1e-9)
        assert euclidean_distance(a, b) == pytest.approx(py_euclidean_distance(a.tolist(), b.tolist()), rel=1e-9)


def test_normalize_rows_have_unit_norm() -> None:
    rng = np.random.default_rng(1)
    m = rng.normal(size=(100, 32)).astype(np.float32) * 50
    norms = np.linalg.norm(normalize(m), axis=1)
    np.testing.assert_allclose(norms, 1.0, rtol=1e-5)


def test_zero_vectors_do_not_produce_nan() -> None:
    m = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 2.0]], dtype=np.float32)
    out = normalize(m)
    assert np.all(np.isfinite(out))
    np.testing.assert_array_equal(out[0], 0.0)
    assert float(np.linalg.norm(out[1])) == pytest.approx(1.0)
    assert cosine_similarity([0, 0, 0], [1, 2, 3]) == 0.0
    assert py_cosine_similarity([0.0, 0.0], [0.0, 0.0]) == 0.0
    sims = cosine_similarity_matrix(np.zeros(3), m)
    np.testing.assert_array_equal(sims, 0.0)


def test_unit_vector_identity_l2_vs_cosine() -> None:
    rng = np.random.default_rng(2)
    for _ in range(20):
        a, b = normalize(rng.normal(size=8)), normalize(rng.normal(size=8))
        assert euclidean_distance(a, b) ** 2 == pytest.approx(2 - 2 * cosine_similarity(a, b), abs=1e-5)


def test_dot_equals_cosine_for_normalized_vectors() -> None:
    a, b = normalize(np.array([3.0, 1.0, 2.0])), normalize(np.array([1.0, 5.0, 0.5]))
    assert dot(a, b) == pytest.approx(cosine_similarity(a, b), abs=1e-6)


def test_cosine_is_scale_invariant_dot_is_not() -> None:
    a, b = np.array([1.0, 2.0]), np.array([2.0, 1.0])
    assert cosine_similarity(a, 10 * b) == pytest.approx(cosine_similarity(a, b))
    assert dot(a, 10 * b) == pytest.approx(10 * dot(a, b))


def test_errors() -> None:
    with pytest.raises(VectorMathError):
        py_dot([1.0], [1.0, 2.0])
    with pytest.raises(VectorMathError):
        cosine_similarity([1.0, 2.0], [1.0, 2.0, 3.0])
    with pytest.raises(VectorMathError):
        normalize([1.0, float("nan")])
    with pytest.raises(VectorMathError):
        cosine_similarity_matrix(np.ones(3), np.ones((4, 2)))


def test_matrix_forms_match_loops() -> None:
    rng = np.random.default_rng(3)
    m = rng.normal(size=(50, 12)).astype(np.float32)
    q = rng.normal(size=12).astype(np.float32)
    cos = cosine_similarity_matrix(q, m)
    d2 = squared_euclidean_matrix(q, m)
    for i in range(50):
        assert cos[i] == pytest.approx(cosine_similarity(q, m[i]), abs=1e-5)
        assert d2[i] == pytest.approx(euclidean_distance(q, m[i]) ** 2, rel=1e-4)
    assert np.all(cos <= 1.0) and np.all(cos >= -1.0)


def test_top_k_matches_full_sort_and_breaks_ties_by_index() -> None:
    rng = np.random.default_rng(4)
    s = rng.normal(size=1000).astype(np.float32)
    np.testing.assert_array_equal(top_k_indices(s, 10), np.argsort(-s, kind="stable")[:10])
    np.testing.assert_array_equal(top_k_indices(s, 10, largest=False), np.argsort(s, kind="stable")[:10])
    ties = np.array([0.5, 0.9, 0.5, 0.9, 0.1], dtype=np.float32)
    assert top_k_indices(ties, 5).tolist() == [1, 3, 0, 2, 4]
    assert top_k_indices(ties, 0).size == 0
    assert top_k_indices(ties, 99).tolist() == [1, 3, 0, 2, 4]
    assert top_k_indices(np.empty(0, dtype=np.float32), 3).size == 0


def test_matvec_matches_blas_matmul() -> None:
    rng = np.random.default_rng(5)
    m = rng.normal(size=(500, 64)).astype(np.float32)
    q = rng.normal(size=64).astype(np.float32)
    out = matvec(m, q)
    assert out.shape == (500,) and out.dtype == np.float32
    np.testing.assert_allclose(out, m @ q, rtol=1e-4, atol=1e-4)
