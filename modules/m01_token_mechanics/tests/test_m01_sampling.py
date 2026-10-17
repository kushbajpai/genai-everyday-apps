"""Decoding math: softmax/temperature, top-k, top-p, penalties, entropy."""

from __future__ import annotations

import math
import random

import pytest
from pydantic import ValidationError

from m01_token_mechanics.sampling import (
    DecodingConfig,
    ToyBigramModel,
    apply_penalties,
    decode_distribution,
    nucleus_size,
    perplexity,
    sample_token,
    shannon_entropy,
    softmax,
    sweep,
    top_k_filter,
    top_p_filter,
)

LOGITS = [9.0, 6.5, 6.0, 5.5, 5.0, 4.0, 3.5, 3.0, 2.5, 1.0]


def test_softmax_sums_to_one_and_is_shift_invariant() -> None:
    p = softmax(LOGITS)
    assert math.isclose(sum(p), 1.0, rel_tol=1e-12)
    shifted = softmax([x + 1000.0 for x in LOGITS])
    assert all(math.isclose(a, b, rel_tol=1e-12) for a, b in zip(p, shifted, strict=True))


def test_softmax_handles_huge_logits_without_overflow() -> None:
    p = softmax([1e6, 0.0])
    assert p == [1.0, 0.0]


def test_temperature_zero_is_greedy_with_stable_ties() -> None:
    assert softmax([1.0, 3.0, 3.0]) != [0, 1, 0]
    assert softmax([1.0, 3.0, 3.0], temperature=0) == [0.0, 1.0, 0.0]


def test_entropy_monotonic_in_temperature() -> None:
    hs = [shannon_entropy(softmax(LOGITS, t)) for t in (0.25, 0.5, 1.0, 2.0, 4.0)]
    assert hs == sorted(hs)
    assert hs[-1] < math.log2(len(LOGITS))  # bounded by the uniform distribution


def test_entropy_known_values() -> None:
    assert shannon_entropy([0.5, 0.5]) == 1.0
    assert shannon_entropy([1.0, 0.0]) == 0.0
    assert math.isclose(perplexity([0.25] * 4), 4.0)


def test_nucleus_size_and_filter() -> None:
    probs = [0.5, 0.3, 0.15, 0.05]
    assert nucleus_size(probs, 0.5) == 1
    assert nucleus_size(probs, 0.8) == 2
    assert nucleus_size(probs, 0.81) == 3
    assert nucleus_size(probs, 1.0) == 4
    filtered = top_p_filter(probs, 0.8)
    assert filtered == pytest.approx([0.625, 0.375, 0.0, 0.0])


def test_nucleus_rejects_bad_p() -> None:
    with pytest.raises(ValueError):
        nucleus_size([1.0], 0.0)


def test_top_k_filter() -> None:
    assert top_k_filter([0.1, 0.6, 0.3], 1) == [0.0, 1.0, 0.0]
    assert top_k_filter([0.1, 0.6, 0.3], 0) == [0.1, 0.6, 0.3]


def test_penalties_formula() -> None:
    out = apply_penalties([5.0, 5.0, 5.0], {0: 3, 1: 1}, frequency_penalty=0.5, presence_penalty=1.0)
    assert out == [5.0 - 1.5 - 1.0, 5.0 - 0.5 - 1.0, 5.0]
    with pytest.raises(IndexError):
        apply_penalties([1.0], {5: 1}, 0.1, 0.1)


def test_decode_distribution_pipeline() -> None:
    stats = decode_distribution(LOGITS, DecodingConfig(temperature=1.0, top_p=0.9))
    assert stats.support_size == 2
    assert stats.top_token == 0
    assert math.isclose(sum(stats.probs), 1.0)
    greedy = decode_distribution(LOGITS, DecodingConfig(temperature=0.0))
    assert greedy.entropy_bits == 0.0 and greedy.perplexity == 1.0


def test_sweep_matches_lab_table() -> None:
    rows = {(r.temperature, r.top_p): r for r in sweep(LOGITS, [1.0, 2.0], [1.0, 0.9])}
    assert round(rows[(1.0, 1.0)].entropy_bits, 3) == 1.002
    assert rows[(1.0, 0.9)].nucleus_size == 2
    assert rows[(2.0, 0.9)].nucleus_size == 6


def test_config_validation() -> None:
    with pytest.raises(ValidationError):
        DecodingConfig(top_p=0.0)
    with pytest.raises(ValidationError):
        DecodingConfig(temperature=-1)


def test_sampling_is_reproducible_and_respects_zero_mass() -> None:
    probs = [0.0, 0.7, 0.0, 0.3]
    draws_a = [sample_token(probs, random.Random(3)) for _ in range(5)]
    draws_b = [sample_token(probs, random.Random(3)) for _ in range(5)]
    assert draws_a == draws_b
    rng = random.Random(0)
    assert {sample_token(probs, rng) for _ in range(500)} == {1, 3}


def test_toy_model_frequency_penalty_breaks_greedy_loop() -> None:
    vocab = ["a", "b", "</s>"]
    model = ToyBigramModel(vocab, {"<s>": {"a": 2.0}, "a": {"b": 3.0, "</s>": 1.0}, "b": {"a": 3.0, "</s>": 1.0}})
    looped = model.generate([], DecodingConfig(temperature=0), max_new_tokens=8, seed=0)
    assert looped == ["a", "b"] * 4
    broken = model.generate([], DecodingConfig(temperature=0, frequency_penalty=2.0), max_new_tokens=8, seed=0)
    assert len(broken) < 8
