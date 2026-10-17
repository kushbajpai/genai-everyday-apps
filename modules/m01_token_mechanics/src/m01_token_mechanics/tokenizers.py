"""Tokenizers: tiktoken when available, a self-trained byte-level BPE otherwise.

Three things live here:

* ``ByteLevelBPE`` -- a complete, dependency-free byte-level BPE (train, encode,
  decode) in the style of GPT-2 / tiktoken. It is the offline fallback and the
  main teaching artifact for the BPE algorithm.
* ``WordPieceTokenizer`` -- greedy longest-match-first WordPiece (BERT style),
  included so the lab can contrast the two algorithms on the same input.
* ``get_tokenizer`` -- the factory production code calls. It prefers tiktoken,
  and falls back to the local BPE if the encoding file cannot be loaded (for
  example in an air-gapped CI runner that blocks the tiktoken CDN).

None of these is Claude's tokenizer: Anthropic does not publish it. Every count
produced here is an *estimate*; exact counts come from ``/v1/messages/count_tokens``.
"""

from __future__ import annotations

import logging
import os
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from functools import lru_cache
from typing import Literal, Protocol, runtime_checkable

from .corpus import TRAINING_CORPUS

__all__ = [
    "PRETOKENIZE_PATTERN",
    "ByteLevelBPE",
    "TiktokenTokenizer",
    "Tokenizer",
    "TokenizerBackend",
    "TokenizerError",
    "WordPieceTokenizer",
    "get_tokenizer",
    "pretokenize",
]

logger = logging.getLogger(__name__)

TokenizerBackend = Literal["auto", "tiktoken", "bpe"]

#: Environment variable that overrides the ``auto`` backend choice.
BACKEND_ENV_VAR = "M01_TOKENIZER"

#: GPT-2/cl100k-style pre-tokenizer written for the stdlib ``re`` module.
#: Branches, in order: English contractions; an optional leading space plus a run
#: of letters; an optional leading space plus 1-3 digits (numbers are chunked, as in
#: cl100k/o200k); an optional leading space plus a run of punctuation/symbols
#: (anything that is neither whitespace nor a letter/digit, plus underscore);
#: whitespace not followed by non-whitespace; any remaining whitespace.
#: The alternation is exhaustive, so ``"".join(findall(text)) == text`` always holds.
PRETOKENIZE_PATTERN = re.compile(
    r"""'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+| ?\d{1,3}| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+"""
)


class TokenizerError(RuntimeError):
    """Raised when a tokenizer backend cannot be constructed or used."""


@runtime_checkable
class Tokenizer(Protocol):
    """Minimal interface every tokenizer backend implements."""

    @property
    def name(self) -> str: ...

    def encode(self, text: str) -> list[int]: ...

    def decode(self, ids: Sequence[int]) -> str: ...

    def token_bytes(self, token_id: int) -> bytes: ...

    def count(self, text: str) -> int: ...


def pretokenize(text: str) -> list[str]:
    """Split text into pre-tokens; BPE merges never cross these boundaries."""
    return PRETOKENIZE_PATTERN.findall(text)


def _merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every non-overlapping occurrence of ``pair`` in ``ids`` with ``new_id``."""
    out: list[int] = []
    i = 0
    n = len(ids)
    first, second = pair
    while i < n:
        if i < n - 1 and ids[i] == first and ids[i + 1] == second:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class ByteLevelBPE:
    """Byte-level Byte-Pair Encoding tokenizer.

    Vocabulary: ids ``0..255`` are the raw bytes; each learned merge ``(a, b)``
    gets the next id. Encoding pre-tokenizes with :data:`PRETOKENIZE_PATTERN`,
    then applies merges inside each pre-token in *rank order* (the merge learned
    first is applied first), exactly like tiktoken.
    """

    def __init__(self, merges: dict[tuple[int, int], int], name: str = "bpe-local") -> None:
        expected = list(range(256, 256 + len(merges)))
        if sorted(merges.values()) != expected:
            raise TokenizerError("merge ids must be contiguous and start at 256")
        self._name = name
        self.merges: dict[tuple[int, int], int] = dict(merges)
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for (a, b), new_id in sorted(self.merges.items(), key=lambda kv: kv[1]):
            if a not in self.vocab or b not in self.vocab:
                raise TokenizerError(f"merge {(a, b)} references an unknown id")
            self.vocab[new_id] = self.vocab[a] + self.vocab[b]
        # Per-instance memo for encoded pre-tokens. Natural text is Zipfian, so a
        # small cache absorbs the vast majority of lookups.
        self._piece_cache: dict[str, tuple[int, ...]] = {}
        self._piece_cache_limit = 50_000

    # ------------------------------------------------------------------ training
    @classmethod
    def train(cls, corpus: str, vocab_size: int, name: str = "bpe-local") -> ByteLevelBPE:
        """Learn ``vocab_size - 256`` merges from ``corpus``.

        Uses the classic word-frequency formulation: count each distinct
        pre-token once with its frequency, then keep an incremental pair-count
        table and a pair -> words index so each merge only touches the words that
        actually contain the winning pair.
        """
        if vocab_size < 256:
            raise ValueError("vocab_size must be >= 256 (the byte alphabet)")
        word_freq = Counter(pretokenize(corpus))
        words: list[list[int]] = [list(w.encode("utf-8")) for w in word_freq]
        freqs: list[int] = list(word_freq.values())

        pair_counts: Counter[tuple[int, int]] = Counter()
        where: defaultdict[tuple[int, int], set[int]] = defaultdict(set)
        for idx, ids in enumerate(words):
            for pair in zip(ids, ids[1:]):
                pair_counts[pair] += freqs[idx]
                where[pair].add(idx)

        merges: dict[tuple[int, int], int] = {}
        for new_id in range(256, vocab_size):
            if not pair_counts:
                break
            # Highest count wins; ties broken by the smallest pair so training is
            # fully deterministic regardless of dict ordering.
            best, best_count = max(
                pair_counts.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1])
            )
            if best_count < 2:
                break
            merges[best] = new_id
            for idx in list(where.pop(best, ())):
                old = words[idx]
                new = _merge_pair(old, best, new_id)
                if new == old:
                    continue
                f = freqs[idx]
                for pair in zip(old, old[1:]):
                    pair_counts[pair] -= f
                    if pair_counts[pair] <= 0:
                        del pair_counts[pair]
                for pair in zip(new, new[1:]):
                    pair_counts[pair] += f
                    where[pair].add(idx)
                words[idx] = new
            pair_counts.pop(best, None)
        logger.debug("trained %s with %d merges", name, len(merges))
        return cls(merges, name=name)

    # ------------------------------------------------------------------ encoding
    @property
    def name(self) -> str:
        return self._name

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def _encode_piece(self, piece: str) -> tuple[int, ...]:
        cached = self._piece_cache.get(piece)
        if cached is not None:
            return cached
        ids = list(piece.encode("utf-8"))
        merges = self.merges
        while len(ids) >= 2:
            # Find the adjacent pair with the lowest merge rank (= earliest learned).
            best_rank: int | None = None
            best_pair: tuple[int, int] | None = None
            for pair in zip(ids, ids[1:]):
                rank = merges.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank, best_pair = rank, pair
            if best_pair is None or best_rank is None:
                break
            ids = _merge_pair(ids, best_pair, best_rank)
        result = tuple(ids)
        if len(self._piece_cache) < self._piece_cache_limit:
            self._piece_cache[piece] = result
        return result

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for piece in pretokenize(text):
            out.extend(self._encode_piece(piece))
        return out

    def count(self, text: str) -> int:
        return sum(len(self._encode_piece(piece)) for piece in pretokenize(text))

    def token_bytes(self, token_id: int) -> bytes:
        try:
            return self.vocab[token_id]
        except KeyError as exc:
            raise TokenizerError(f"unknown token id {token_id}") from exc

    def decode(self, ids: Sequence[int]) -> str:
        # Individual tokens may hold partial UTF-8 sequences (e.g. 1 of an emoji's
        # 4 bytes); only the concatenation is guaranteed to be valid.
        return b"".join(self.token_bytes(i) for i in ids).decode("utf-8", errors="replace")


class TiktokenTokenizer:
    """Adapter that exposes a ``tiktoken.Encoding`` through :class:`Tokenizer`."""

    def __init__(self, encoding_name: str = "o200k_base") -> None:
        try:
            import tiktoken
        except ImportError as exc:  # pragma: no cover - tiktoken is a declared dependency
            raise TokenizerError("tiktoken is not installed") from exc
        try:
            self._enc = tiktoken.get_encoding(encoding_name)
        except Exception as exc:  # network/proxy/cache errors surface as many types
            raise TokenizerError(
                f"could not load tiktoken encoding {encoding_name!r}: {exc}"
            ) from exc
        self._name = f"tiktoken:{encoding_name}"

    @property
    def name(self) -> str:
        return self._name

    def encode(self, text: str) -> list[int]:
        # disallowed_special=() treats "<|endoftext|>" in user data as plain text
        # instead of raising -- untrusted input must never crash the counter.
        return self._enc.encode(text, disallowed_special=())

    def count(self, text: str) -> int:
        return len(self.encode(text))

    def token_bytes(self, token_id: int) -> bytes:
        return self._enc.decode_single_token_bytes(token_id)

    def decode(self, ids: Sequence[int]) -> str:
        return self._enc.decode(list(ids))


class WordPieceTokenizer:
    """Greedy longest-match-first WordPiece, as used by BERT.

    Words are split on whitespace and punctuation first. Each word is then
    consumed left to right by the longest vocabulary entry that matches; pieces
    after the first carry the ``##`` continuation prefix. If any position cannot
    be matched, the *whole word* becomes ``[UNK]`` -- the key behavioural
    difference from byte-level BPE, which can never produce an unknown token.
    """

    _BASIC_SPLIT = re.compile(r"\w+|[^\w\s]", re.UNICODE)

    def __init__(
        self,
        vocab: Iterable[str],
        unk_token: str = "[UNK]",
        max_chars_per_word: int = 100,
        lowercase: bool = True,
    ) -> None:
        self.vocab: frozenset[str] = frozenset(vocab)
        if not self.vocab:
            raise ValueError("vocab must not be empty")
        self.unk_token = unk_token
        self.max_chars_per_word = max_chars_per_word
        self.lowercase = lowercase

    def tokenize(self, text: str) -> list[str]:
        if self.lowercase:
            text = text.lower()
        pieces: list[str] = []
        for word in self._BASIC_SPLIT.findall(text):
            pieces.extend(self._tokenize_word(word))
        return pieces

    def _tokenize_word(self, word: str) -> list[str]:
        if len(word) > self.max_chars_per_word:
            return [self.unk_token]
        out: list[str] = []
        start = 0
        while start < len(word):
            end = len(word)
            match: str | None = None
            while start < end:
                candidate = word[start:end]
                if start > 0:
                    candidate = "##" + candidate
                if candidate in self.vocab:
                    match = candidate
                    break
                end -= 1
            if match is None:
                return [self.unk_token]
            out.append(match)
            start = end
        return out


@lru_cache(maxsize=4)
def _trained_fallback(vocab_size: int) -> ByteLevelBPE:
    return ByteLevelBPE.train(TRAINING_CORPUS, vocab_size=vocab_size, name=f"bpe-local-{vocab_size}")


#: Size of the fallback vocabulary: 256 bytes + up to 768 learned merges.
FALLBACK_VOCAB_SIZE = 1024


def get_tokenizer(
    backend: TokenizerBackend = "auto",
    encoding_name: str = "o200k_base",
) -> Tokenizer:
    """Return a tokenizer, preferring tiktoken and falling back to local BPE.

    ``backend="auto"`` honours the ``M01_TOKENIZER`` environment variable
    (``tiktoken`` or ``bpe``) so CI can pin the deterministic fallback.
    ``backend="tiktoken"`` raises :class:`TokenizerError` instead of falling back.
    """
    if backend == "auto":
        override = os.environ.get(BACKEND_ENV_VAR, "").strip().lower()
        if override in ("tiktoken", "bpe"):
            backend = override  # type: ignore[assignment]
    if backend == "bpe":
        return _trained_fallback(FALLBACK_VOCAB_SIZE)
    if backend == "tiktoken":
        return _cached_tiktoken(encoding_name)
    try:
        return _cached_tiktoken(encoding_name)
    except TokenizerError as exc:
        logger.warning("tiktoken unavailable (%s); using local byte-level BPE estimate", exc)
        return _trained_fallback(FALLBACK_VOCAB_SIZE)


@lru_cache(maxsize=8)
def _cached_tiktoken(encoding_name: str) -> TiktokenTokenizer:
    return TiktokenTokenizer(encoding_name)
