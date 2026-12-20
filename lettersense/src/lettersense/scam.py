"""Deterministic scam heuristics.

The model's judgement is good but not guaranteed, so for text we also run a cheap
rule-based check and never let the final risk be *lower* than what the rules found.
"""

from __future__ import annotations

import re

from .models import Level, ScamAssessment

# (pattern, human-readable signal, weight)
_RULES: list[tuple[re.Pattern[str], str, int]] = [
    (re.compile(r"\bgift\s*cards?\b", re.I), "Asks for payment in gift cards", 3),
    (re.compile(r"\b(bitcoin|crypto|usdt|btc wallet)\b", re.I), "Asks for cryptocurrency", 3),
    (
        re.compile(r"\bwire\s+transfer\b|\bwestern\s+union\b|\bmoneygram\b", re.I),
        "Asks for an untraceable money transfer",
        2,
    ),
    (
        re.compile(r"\b(otp|one[- ]time\s+password|pin|cvv)\b", re.I),
        "Asks you to share a code, PIN or card security number",
        3,
    ),
    (
        re.compile(r"\b(within|in)\s+(24|48)\s+hours\b|\bimmediately\b|\bact now\b", re.I),
        "Creates extreme urgency",
        1,
    ),
    (
        re.compile(r"\b(arrest|warrant|police|suspend(ed)?\s+your\s+account)\b", re.I),
        "Threatens arrest or account suspension",
        2,
    ),
    (
        re.compile(r"https?://(bit\.ly|tinyurl\.com|t\.co|goo\.gl|rb\.gy|cutt\.ly)/", re.I),
        "Uses a shortened link that hides the real website",
        2,
    ),
    (
        re.compile(r"\b(you('ve| have)\s+won|lottery|prize\s+claim)\b", re.I),
        "Claims you won a prize or lottery",
        2,
    ),
]

_ORDER = [Level.LOW, Level.MEDIUM, Level.HIGH]


def heuristic_assessment(text: str) -> ScamAssessment:
    score = 0
    signals: list[str] = []
    for pattern, signal, weight in _RULES:
        if pattern.search(text):
            score += weight
            signals.append(signal)
    level = Level.HIGH if score >= 4 else Level.MEDIUM if score >= 2 else Level.LOW
    return ScamAssessment(level=level, signals=signals)


def merge(model: ScamAssessment, rules: ScamAssessment) -> ScamAssessment:
    """Take the higher risk level and the union of signals (model's first, de-duplicated)."""
    level = max(model.level, rules.level, key=_ORDER.index)
    seen = {s.lower() for s in model.signals}
    extra = [s for s in rules.signals if s.lower() not in seen]
    return ScamAssessment(level=level, signals=[*model.signals, *extra])
