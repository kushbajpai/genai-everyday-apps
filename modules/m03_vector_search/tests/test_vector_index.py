"""InMemoryVectorIndex: metrics, growth, validation, brute-force agreement."""

from __future__ import annotations

import numpy as np
import pytest

from m03_vector_search import InMemoryVectorIndex, Metric, VectorMathError

DOCS = {
    "short_on_topic": [1.0, 0.9, 0.0],
    "long_on_topic": [10.0, 9.0, 0.0],
    "long_off_topic": [6.0, 0.0, 6.0],
}
QUERY = np.array([1.0, 1.0, 0.0])


def _index(metric: Metric) -> InMemoryVectorIndex:
    idx = InMemoryVectorIndex(dim=3, metric=metric)
    idx.add(list(DOCS), np.array(list(DOCS.values())))
    return idx


def test_metric_semantics() -> None:
    dot_ids = [h.id for h in _index(Metric.DOT).search(QUERY, 3)]
    assert dot_ids == ["long_on_topic", "long_off_topic", "short_on_topic"]  # magnitude wins
    cos = _index(Metric.COSINE).search(QUERY, 3)
    assert {cos[0].id, cos[1].id} == {"short_on_topic", "long_on_topic"}
    assert cos[0].score == pytest.approx(cos[1].score, abs=1e-6)
    assert cos[2].id == "long_off_topic" and cos[2].score == pytest.approx(0.5, abs=1e-6)
    l2 = _index(Metric.L2).search(QUERY, 3)
    assert [h.id for h in l2] == ["short_on_topic", "long_off_topic", "long_on_topic"]
    assert l2[0].score == pytest.approx(-0.1, abs=1e-5)


def test_cosine_rows_stored_normalized() -> None:
    idx = _index(Metric.COSINE)
    np.testing.assert_allclose(np.linalg.norm(idx.matrix, axis=1), 1.0, rtol=1e-6)
    with pytest.raises(ValueError):
        idx.matrix[0, 0] = 5.0  # read-only view


def test_growth_and_bruteforce_agreement() -> None:
    rng = np.random.default_rng(0)
    vecs = rng.normal(size=(3000, 16)).astype(np.float32)
    idx = InMemoryVectorIndex(dim=16, initial_capacity=4)
    for start in range(0, 3000, 250):
        idx.add([f"d{i}" for i in range(start, start + 250)], vecs[start : start + 250])
    assert len(idx) == 3000
    q = rng.normal(size=16).astype(np.float32)
    brute = (vecs / np.linalg.norm(vecs, axis=1, keepdims=True)) @ (q / np.linalg.norm(q))
    expected = [f"d{i}" for i in np.argsort(-brute)[:10]]
    assert [h.id for h in idx.search(q, 10)] == expected


def test_zero_query_and_zero_rows() -> None:
    idx = InMemoryVectorIndex(dim=3)
    idx.add(["zero", "x"], np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
    assert np.all(idx.scores(np.zeros(3)) == 0.0)
    hits = idx.search(np.array([1.0, 0.0, 0.0]), 2)
    assert hits[0].id == "x" and hits[1].id == "zero" and hits[1].score == 0.0


def test_validation_and_empty() -> None:
    idx = InMemoryVectorIndex(dim=3)
    assert idx.search(np.ones(3), 5) == []
    with pytest.raises(VectorMathError):
        idx.add(["a"], np.ones((1, 4)))
    with pytest.raises(ValueError):
        idx.add(["a", "b"], np.ones((1, 3)))
    with pytest.raises(ValueError):
        idx.add(["a", "a"], np.ones((2, 3)))
    idx.add(["a"], np.ones((1, 3)))
    with pytest.raises(ValueError):
        idx.add(["a"], np.ones((1, 3)))
    with pytest.raises(VectorMathError):
        idx.search(np.ones(4), 1)
    with pytest.raises(VectorMathError):
        idx.add(["nan"], np.array([[np.nan, 0, 0]]))
    assert len(idx) == 1
    assert idx.search(np.ones(3), 0) == []
    with pytest.raises(ValueError):
        InMemoryVectorIndex(dim=0)
