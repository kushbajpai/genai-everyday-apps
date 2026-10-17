"""Small, dependency-free text utilities shared by the offline components.

The deterministic embedder, the lexical cross-scorer, the lexical entailment
judge and the heuristic LLM all need the same notion of a "content term".
Keeping it in one module guarantees they agree with each other.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[$])")
_NUMBER_RE = re.compile(r"^\d+(?:\.\d+)?$")

STOPWORDS: frozenset[str] = frozenset(
    """
    a about above after again against all am an and any are as at be because been before being
    below between both but by can could did do does doing down during each few for from further
    had has have having he her here hers herself him himself his how i if in into is it its itself
    just me more most my myself no nor of off on once only or other our ours ourselves out over own
    same she should so some such than that the their theirs them themselves then there these they
    this those through to too under until up very was we were what when where which while who whom
    why will with would you your yours yourself yourselves may might must shall also per via etc
    i'm im ive let lets please tell know get got want need use using used one
    """.split()
)

NEGATIONS: frozenset[str] = frozenset({"not", "never", "no", "none", "cannot", "excluded", "excludes"})


def normalize_number(token: str) -> str:
    """'1,500.00' -> '1500', '0.42' -> '0.42'. Thousands separators are dropped."""
    cleaned = token.replace(",", "")
    if "." in cleaned:
        whole, frac = cleaned.split(".", 1)
        frac = frac.rstrip("0")
        return f"{whole}.{frac}" if frac else whole
    return cleaned


def stem(token: str) -> str:
    """A tiny, predictable suffix stripper (not Porter; good enough for tests)."""
    if _NUMBER_RE.match(token) or len(token) <= 3:
        return token
    for suffix, replacement, min_len in (
        ("ies", "y", 5),
        ("ing", "", 6),
        ("ed", "", 5),
        ("es", "", 6),
        ("s", "", 4),
    ):
        if suffix == "ed" and token.endswith("eed"):
            continue
        if token.endswith(suffix) and len(token) >= min_len and not token.endswith("ss"):
            return token[: -len(suffix)] + replacement
    return token


def tokenize(text: str) -> list[str]:
    """Lower-case word and number tokens; numbers are normalised."""
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text.lower()):
        tokens.append(normalize_number(raw) if raw[0].isdigit() else raw)
    return tokens


def content_terms(text: str) -> list[str]:
    """Stemmed tokens with stop-words removed, order preserved (duplicates kept)."""
    return [stem(t) for t in tokenize(text) if t not in STOPWORDS]


def bigrams(terms: Iterable[str]) -> list[tuple[str, str]]:
    """Consecutive pairs of content terms."""
    seq = list(terms)
    return list(zip(seq, seq[1:], strict=False))


def is_number(term: str) -> bool:
    return bool(_NUMBER_RE.match(term))


def split_sentences(text: str) -> list[str]:
    """Split prose into sentences; every non-empty line is at least one unit.

    Markdown table rows and list items are lines, so they become their own
    "sentences" - which is the behaviour we want for extractive answering.
    """
    sentences: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        sentences.extend(part.strip() for part in _SENTENCE_RE.split(stripped) if part.strip())
    return sentences


def normalize_ws(text: str) -> str:
    """Collapse whitespace and lower-case; used for substring 'must contain' checks."""
    return " ".join(text.lower().split())
