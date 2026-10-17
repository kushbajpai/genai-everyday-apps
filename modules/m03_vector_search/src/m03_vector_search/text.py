"""Tokenization shared by BM25 and the hashing embedder.

Technical text (logs, tickets, stack traces) breaks naive tokenizers:
``ORA-00942``, ``TXN-7731-QZ``, ``10.0.4.17:5432`` and ``ECONNREFUSED`` are the
most valuable tokens in a log line and the first ones a whitespace/punctuation
splitter destroys. This tokenizer therefore emits *both* the compound token and
its parts::

    "ORA-00942" -> ["ora-00942", "ora", "00942"]

so an exact-ID query matches the compound and a partial query ("ora error")
still matches the part.

Negation words (``not``, ``no``, ``never``, ``without``) are deliberately NOT
stopwords: removing them is one of the classic ways a pipeline becomes blind to
"no timeout observed" vs. "timeout observed".
"""

from __future__ import annotations

import re
from collections.abc import Iterator

#: Compound tokens: alphanumerics joined by - _ . : / (IDs, IPs, paths, codes).
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_.:/][a-z0-9]+)*")
_PART_RE = re.compile(r"[a-z0-9]+")

STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
        "in", "into", "is", "it", "its", "of", "on", "or", "that", "the", "this", "to",
        "was", "were", "will", "with", "while", "after", "before", "during", "when",
    }
)  # fmt: skip


def iter_tokens(text: str, *, keep_stopwords: bool = False) -> Iterator[str]:
    """Yield normalized tokens: compound tokens followed by their parts."""
    for match in _TOKEN_RE.finditer(text.lower()):
        tok = match.group(0)
        parts = _PART_RE.findall(tok)
        if len(parts) == 1:
            if keep_stopwords or tok not in STOPWORDS:
                yield tok
            continue
        yield tok
        for part in parts:
            if keep_stopwords or part not in STOPWORDS:
                yield part


def tokenize(text: str, *, keep_stopwords: bool = False) -> list[str]:
    """Materialized form of :func:`iter_tokens`."""
    return list(iter_tokens(text, keep_stopwords=keep_stopwords))
