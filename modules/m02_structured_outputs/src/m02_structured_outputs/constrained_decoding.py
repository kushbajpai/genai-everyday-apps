"""Local simulation of constrained decoding: free sampling vs logit bias vs grammar masking.

Hosted Claude does not expose logits, logit bias or sampling temperature
(claude-opus-5-5 rejects ``temperature``/``top_p``/``top_k``), so the mechanics
are taught with a toy model. The toy vocabulary and grammar are tiny, but the
algorithm is exactly what Outlines, llama.cpp GBNF grammars and server-side
JSON-schema modes do: at every step compute the set of tokens the grammar
allows from the current state, set every other logit to -inf, then sample.

Target language (a 2-field JSON object)::

    {"status":("ok"|"error"),"count":DIGIT{1,3}}
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Final, Literal

EOS: Final[str] = "<eos>"
VOCAB: Final[tuple[str, ...]] = (
    "{", "}", '"status"', '"count"', ":", ",", '"ok"', '"error"',
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "Sure", "!", " Here", " is", "```", "json", "\n", " ", "'ok'", EOS,
)
CHATTY: Final[frozenset[str]] = frozenset({"Sure", "!", " Here", " is", "```", "json", "\n", " ", "'ok'"})
STRUCTURAL: Final[frozenset[str]] = frozenset(VOCAB) - CHATTY
DIGITS: Final[frozenset[str]] = frozenset("0123456789")

Strategy = Literal["unconstrained", "logit_bias", "grammar"]


class State(IntEnum):
    START = 0
    KEY_STATUS = 1
    COLON_1 = 2
    VALUE_STATUS = 3
    COMMA = 4
    KEY_COUNT = 5
    COLON_2 = 6
    FIRST_DIGIT = 7
    DIGIT_2 = 8
    DIGIT_3 = 9
    CLOSE = 10
    DONE = 11
    DEAD = 12


_TRANSITIONS: Final[dict[State, dict[str, State]]] = {
    State.START: {"{": State.KEY_STATUS},
    State.KEY_STATUS: {'"status"': State.COLON_1},
    State.COLON_1: {":": State.VALUE_STATUS},
    State.VALUE_STATUS: {'"ok"': State.COMMA, '"error"': State.COMMA},
    State.COMMA: {",": State.KEY_COUNT},
    State.KEY_COUNT: {'"count"': State.COLON_2},
    State.COLON_2: {":": State.FIRST_DIGIT},
    # JSON forbids leading zeros: "0" must be the whole number, 1-9 may continue.
    State.FIRST_DIGIT: {"0": State.CLOSE, **{d: State.DIGIT_2 for d in DIGITS - {"0"}}},
    State.DIGIT_2: {**{d: State.DIGIT_3 for d in DIGITS}, "}": State.DONE},
    State.DIGIT_3: {**{d: State.CLOSE for d in DIGITS}, "}": State.DONE},
    State.CLOSE: {"}": State.DONE},
    State.DONE: {EOS: State.DONE},
}


def allowed_tokens(state: State) -> frozenset[str]:
    """The grammar mask: which tokens may legally follow in ``state``."""
    return frozenset(_TRANSITIONS.get(state, {}))


def step(state: State, token: str) -> State:
    return _TRANSITIONS.get(state, {}).get(token, State.DEAD)


def toy_logits(state: State, rng: random.Random, *, skill: float = 6.0, chattiness: float = 1.0) -> dict[str, float]:
    """A 'model' that mostly knows the format but likes to chat: noise + chat prior + format prior."""
    preferred = allowed_tokens(state)
    logits: dict[str, float] = {}
    for tok in VOCAB:
        value = rng.gauss(0.0, 1.0)
        if tok in CHATTY:
            value += chattiness
        if tok in preferred:
            value += skill
        logits[tok] = value
    return logits


def sample(logits: dict[str, float], rng: random.Random, temperature: float = 1.0) -> str:
    """Softmax sampling with temperature, numerically stable. Tokens at -inf are never chosen."""
    finite = {t: v / temperature for t, v in logits.items() if v != -math.inf}
    if not finite:
        raise ValueError("every token is masked; the grammar has no legal continuation")
    peak = max(finite.values())
    weights = {t: math.exp(v - peak) for t, v in finite.items()}
    total = sum(weights.values())
    r = rng.random() * total
    acc = 0.0
    for tok, w in weights.items():
        acc += w
        if r <= acc:
            return tok
    return next(reversed(weights))  # pragma: no cover - float rounding guard


def generate(strategy: Strategy, rng: random.Random, *, max_steps: int = 24, bias: float = 3.0) -> str:
    state = State.START
    out: list[str] = []
    for _ in range(max_steps):
        logits = toy_logits(state, rng)
        if strategy == "logit_bias":
            # Static bias: state-unaware. Pushes toward structural tokens but cannot enforce ORDER.
            for tok in logits:
                logits[tok] += bias if tok in STRUCTURAL else -bias
        elif strategy == "grammar":
            legal = allowed_tokens(state)
            logits = {t: (v if t in legal else -math.inf) for t, v in logits.items()}
        tok = sample(logits, rng)
        if tok == EOS:
            break
        out.append(tok)
        state = step(state, tok)
    return "".join(out)


def is_valid(text: str) -> bool:
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return False
    return (
        isinstance(obj, dict)
        and set(obj) == {"status", "count"}
        and obj["status"] in {"ok", "error"}
        and isinstance(obj["count"], int)
    )


@dataclass(frozen=True, slots=True)
class DecodingReport:
    strategy: Strategy
    samples: int
    valid: int
    examples: Sequence[str] = field(default_factory=tuple)

    @property
    def validity_rate(self) -> float:
        return self.valid / self.samples if self.samples else 0.0


def run_experiment(
    strategy: Strategy, *, samples: int = 500, seed: int = 7, max_steps: int = 24
) -> DecodingReport:
    """Sample ``samples`` outputs. A small ``max_steps`` simulates ``stop_reason == "max_tokens"``."""
    rng = random.Random(seed)
    outputs = [generate(strategy, rng, max_steps=max_steps) for _ in range(samples)]
    return DecodingReport(
        strategy=strategy,
        samples=samples,
        valid=sum(is_valid(o) for o in outputs),
        examples=tuple(outputs[:3]),
    )
