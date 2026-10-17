"""Reciprocal Rank Fusion against hand-computed fixtures."""

from __future__ import annotations

import pytest

from m03_vector_search import reciprocal_rank_fusion


def test_hand_computed_k60() -> None:
    fused = reciprocal_rank_fusion({"bm25": ["A", "B", "C"], "dense": ["B", "C", "D"]}, k=60)
    expected = {
        "B": 1 / 62 + 1 / 61,  # 0.032522
        "C": 1 / 63 + 1 / 62,  # 0.031002
        "A": 1 / 61,  # 0.016393
        "D": 1 / 63,  # 0.015873
    }
    assert [h.doc_id for h in fused] == ["B", "C", "A", "D"]
    for h in fused:
        assert h.score == pytest.approx(expected[h.doc_id], rel=1e-12)
    assert fused[0].ranks == {"bm25": 2, "dense": 1}
    assert fused[2].ranks == {"bm25": 1}


def test_k_controls_consensus_vs_top_heavy() -> None:
    rankings = {"bm25": ["A", "B", "C"], "dense": ["D", "C", "B"]}
    # k=0: A = D = 1.0 beat B = C = 1/2 + 1/3. Tie A/D broken by first-seen.
    top_heavy = reciprocal_rank_fusion(rankings, k=0)
    assert [h.doc_id for h in top_heavy] == ["A", "D", "B", "C"]
    assert top_heavy[0].score == pytest.approx(1.0)
    assert top_heavy[2].score == pytest.approx(1 / 2 + 1 / 3)
    # k=60: consensus wins; B and C both 1/62 + 1/63 > 1/61.
    consensus = reciprocal_rank_fusion(rankings, k=60)
    assert [h.doc_id for h in consensus][:2] == ["B", "C"]
    assert consensus[0].score == pytest.approx(1 / 62 + 1 / 63)


def test_tie_break_rules() -> None:
    fused = reciprocal_rank_fusion({"x": ["A", "B"], "y": ["B", "A"]}, k=0)
    assert [h.doc_id for h in fused] == ["A", "B"]
    assert fused[0].score == fused[1].score == pytest.approx(1.5)
    # Same score, but one doc appears in two lists: it wins.
    fused2 = reciprocal_rank_fusion({"x": ["P", "Q"], "y": ["Z", "Q"]}, k=2)
    # P = 1/3, Z = 1/3, Q = 1/4 + 1/4 = 0.5
    assert [h.doc_id for h in fused2] == ["Q", "P", "Z"]


def test_weights() -> None:
    fused = reciprocal_rank_fusion({"bm25": ["A"], "dense": ["B"]}, k=60, weights={"dense": 2.0})
    assert [h.doc_id for h in fused] == ["B", "A"]
    assert fused[0].score == pytest.approx(2 / 61)
    zero = reciprocal_rank_fusion({"bm25": ["A"], "dense": ["B"]}, k=60, weights={"bm25": 0.0})
    assert zero[-1].doc_id == "A" and zero[-1].score == 0.0


def test_duplicates_empty_and_top_n() -> None:
    fused = reciprocal_rank_fusion({"x": ["A", "A", "B"]}, k=60)
    assert [h.doc_id for h in fused] == ["A", "B"]
    assert fused[1].ranks == {"x": 3}
    assert reciprocal_rank_fusion({}) == []
    assert reciprocal_rank_fusion({"x": [], "y": []}) == []
    assert len(reciprocal_rank_fusion({"x": list("ABCDE")}, top_n=2)) == 2
    assert reciprocal_rank_fusion({"x": list("ABC")}, top_n=0) == []


def test_validation() -> None:
    with pytest.raises(ValueError):
        reciprocal_rank_fusion({"x": ["A"]}, k=-1)
    with pytest.raises(ValueError):
        reciprocal_rank_fusion({"x": ["A"]}, weights={"nope": 1.0})
    with pytest.raises(ValueError):
        reciprocal_rank_fusion({"x": ["A"]}, weights={"x": -1.0})
