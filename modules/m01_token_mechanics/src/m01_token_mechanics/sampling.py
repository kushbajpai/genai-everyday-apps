"""Local, exact simulation of LLM decoding: penalties, temperature, top-k, top-p.

Frontier APIs such as ``claude-opus-5-5`` no longer accept ``temperature`` /
``top_p`` / ``top_k`` (the request is rejected with HTTP 400), but the math
still governs every open-weights model, every older API model, and your
intuition about why outputs vary. This module implements the pipeline used by
common inference servers, in this order::

    logits -> repetition penalties -> / temperature -> softmax -> top-k -> top-p -> sample

Everything is pure Python on small vectors so results are bit-for-bit
reproducible in tests.
"""

from __future__ import annotations

import logging
import math
import random
from collections.abc import Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "DecodingConfig",
    "DistributionStats",
    "SweepRow",
    "ToyBigramModel",
    "apply_penalties",
    "decode_distribution",
    "nucleus_size",
    "perplexity",
    "sample_token",
    "shannon_entropy",
    "softmax",
    "sweep",
    "top_k_filter",
    "top_p_filter",
]

logger = logging.getLogger(__name__)


class DecodingConfig(BaseModel):
    """Sampling knobs with the conventional valid ranges.

    ``temperature == 0`` means greedy (argmax). ``top_k == 0`` disables top-k.
    ``top_p == 1.0`` disables nucleus sampling.
    """

    model_config = ConfigDict(frozen=True)

    temperature: float = Field(default=1.0, ge=0.0, le=5.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    top_k: int = Field(default=0, ge=0)
    frequency_penalty: float = Field(default=0.0, ge=-2.0, le=2.0)
    presence_penalty: float = Field(default=0.0, ge=-2.0, le=2.0)


class DistributionStats(BaseModel):
    """Summary of the final distribution the sampler draws from."""

    probs: list[float]
    entropy_bits: float
    perplexity: float
    support_size: int = Field(description="tokens with non-zero probability")
    top_token: int
    top_prob: float


class SweepRow(BaseModel):
    temperature: float
    top_p: float
    entropy_bits: float
    nucleus_size: int
    top_prob: float


def softmax(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    """Numerically stable softmax of ``logits / temperature``.

    Subtracting the max logit before exponentiating prevents overflow
    (``exp(1000)`` is ``inf``) without changing the result, because softmax is
    invariant to adding a constant to every logit. ``temperature == 0`` returns
    the greedy one-hot distribution (ties go to the lowest index).
    """
    if not logits:
        raise ValueError("logits must not be empty")
    if temperature < 0:
        raise ValueError("temperature must be >= 0")
    if temperature == 0:
        best = max(range(len(logits)), key=lambda i: (logits[i], -i))
        return [1.0 if i == best else 0.0 for i in range(len(logits))]
    scaled = [x / temperature for x in logits]
    m = max(scaled)
    exps = [math.exp(x - m) if x != -math.inf else 0.0 for x in scaled]
    total = math.fsum(exps)
    return [e / total for e in exps]


def apply_penalties(
    logits: Sequence[float],
    counts: Mapping[int, int],
    frequency_penalty: float = 0.0,
    presence_penalty: float = 0.0,
) -> list[float]:
    """OpenAI-style additive penalties on the raw logits.

    ``logit[j] -= count[j] * frequency_penalty + (count[j] > 0) * presence_penalty``

    Frequency scales with how often a token already appeared; presence is a
    flat, one-time tax on any token that appeared at all.
    """
    out = list(logits)
    for token_id, c in counts.items():
        if c <= 0:
            continue
        if not 0 <= token_id < len(out):
            raise IndexError(f"token id {token_id} outside vocabulary of {len(out)}")
        out[token_id] -= c * frequency_penalty + presence_penalty
    return out


def _renormalize(probs: list[float]) -> list[float]:
    total = math.fsum(probs)
    if total <= 0:
        raise ValueError("cannot renormalize an all-zero distribution")
    return [p / total for p in probs]


def top_k_filter(probs: Sequence[float], k: int) -> list[float]:
    """Keep the ``k`` most probable tokens (ties broken by lower index), renormalize."""
    if k <= 0 or k >= len(probs):
        return list(probs)
    keep = set(sorted(range(len(probs)), key=lambda i: (-probs[i], i))[:k])
    return _renormalize([p if i in keep else 0.0 for i, p in enumerate(probs)])


def nucleus_size(probs: Sequence[float], top_p: float) -> int:
    """Smallest number of top tokens whose cumulative probability reaches ``top_p``."""
    if not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0, 1]")
    cumulative = 0.0
    ordered = sorted(probs, reverse=True)
    for n, p in enumerate(ordered, start=1):
        cumulative += p
        # Small epsilon so top_p=1.0 is not defeated by float rounding.
        if cumulative >= top_p - 1e-12:
            return n
    return len(ordered)


def top_p_filter(probs: Sequence[float], top_p: float) -> list[float]:
    """Nucleus sampling: keep the smallest top set with mass >= ``top_p``, renormalize."""
    if top_p >= 1.0:
        return list(probs)
    n = nucleus_size(probs, top_p)
    keep = set(sorted(range(len(probs)), key=lambda i: (-probs[i], i))[:n])
    return _renormalize([p if i in keep else 0.0 for i, p in enumerate(probs)])


def shannon_entropy(probs: Sequence[float]) -> float:
    """H(p) = -sum p_i log2 p_i, in bits. Zero-probability terms contribute 0."""
    h = -math.fsum(p * math.log2(p) for p in probs if p > 0)
    return h if h > 0.0 else 0.0  # normalizes -0.0 for one-hot distributions


def perplexity(probs: Sequence[float]) -> float:
    """2**H: the 'effective number of equally likely choices'."""
    return 2.0 ** shannon_entropy(probs)


def decode_distribution(
    logits: Sequence[float],
    config: DecodingConfig,
    counts: Mapping[int, int] | None = None,
) -> DistributionStats:
    """Run the full decoding pipeline and describe the resulting distribution."""
    adjusted = apply_penalties(
        logits, counts or {}, config.frequency_penalty, config.presence_penalty
    )
    probs = softmax(adjusted, config.temperature)
    probs = top_k_filter(probs, config.top_k)
    probs = top_p_filter(probs, config.top_p)
    top = max(range(len(probs)), key=lambda i: (probs[i], -i))
    return DistributionStats(
        probs=probs,
        entropy_bits=shannon_entropy(probs),
        perplexity=perplexity(probs),
        support_size=sum(1 for p in probs if p > 0),
        top_token=top,
        top_prob=probs[top],
    )


def sample_token(probs: Sequence[float], rng: random.Random) -> int:
    """Inverse-CDF sampling with an injected RNG (seeded => reproducible)."""
    r = rng.random()
    cumulative = 0.0
    last_nonzero = 0
    for i, p in enumerate(probs):
        if p <= 0:
            continue
        last_nonzero = i
        cumulative += p
        if r < cumulative:
            return i
    return last_nonzero  # guards against cumulative summing to 0.9999999


def sweep(
    logits: Sequence[float],
    temperatures: Sequence[float],
    top_ps: Sequence[float],
) -> list[SweepRow]:
    """Grid of (temperature, top_p) -> entropy, nucleus size and top probability.

    ``nucleus_size`` is measured on the temperature-scaled distribution *before*
    the top-p cut (how many tokens survive); entropy is measured *after* it
    (what the sampler actually draws from).
    """
    rows: list[SweepRow] = []
    for t in temperatures:
        base = softmax(logits, t)
        for p in top_ps:
            final = top_p_filter(base, p)
            rows.append(
                SweepRow(
                    temperature=t,
                    top_p=p,
                    entropy_bits=shannon_entropy(final),
                    nucleus_size=nucleus_size(base, p),
                    top_prob=max(final),
                )
            )
    return rows


class ToyBigramModel:
    """A tiny 'language model': logits for the next token depend on the last token.

    It exists to make the autoregressive loop tangible -- generate, append,
    re-score -- and to show repetition penalties breaking loops.
    """

    def __init__(self, vocab: Sequence[str], table: Mapping[str, Mapping[str, float]],
                 default_logit: float = -4.0) -> None:
        self.vocab = list(vocab)
        self.index = {tok: i for i, tok in enumerate(self.vocab)}
        self._rows: dict[str, list[float]] = {}
        for prev, row in table.items():
            logits = [default_logit] * len(self.vocab)
            for tok, value in row.items():
                logits[self.index[tok]] = value
            self._rows[prev] = logits
        self._default = [default_logit] * len(self.vocab)

    def next_logits(self, context: Sequence[int]) -> list[float]:
        prev = self.vocab[context[-1]] if context else "<s>"
        return list(self._rows.get(prev, self._default))

    def generate(
        self,
        prompt: Sequence[str],
        config: DecodingConfig,
        max_new_tokens: int,
        seed: int,
        stop_token: str = "</s>",
    ) -> list[str]:
        """The autoregressive loop: score -> transform -> sample -> append -> repeat."""
        rng = random.Random(seed)
        context = [self.index[t] for t in prompt]
        counts: dict[int, int] = {}
        out: list[str] = []
        for _ in range(max_new_tokens):
            stats = decode_distribution(self.next_logits(context), config, counts)
            token = sample_token(stats.probs, rng)
            word = self.vocab[token]
            if word == stop_token:
                break
            out.append(word)
            context.append(token)
            counts[token] = counts.get(token, 0) + 1
        logger.debug("generated %d tokens with %s", len(out), config)
        return out
