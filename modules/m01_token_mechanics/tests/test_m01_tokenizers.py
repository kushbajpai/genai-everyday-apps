"""Tokenizer tests: BPE training/encoding invariants, fallback path, WordPiece."""

from __future__ import annotations

import pytest

from m01_token_mechanics import tokenizers as tk
from m01_token_mechanics.corpus import TRAINING_CORPUS, corpus_sha256
from m01_token_mechanics.tokenizers import (
    ByteLevelBPE,
    TokenizerError,
    WordPieceTokenizer,
    get_tokenizer,
    pretokenize,
)

EDGE_CASES = [
    "",
    "Hello world",
    "tokens ",
    "   leading and trailing   ",
    "a        b",
    "\t\tindented\n\n\nlines\r\n",
    "1234567890",
    "1,234,567.89",
    "def f(x: int) -> int:\n    return x ** 2",
    "snake_case_identifier __dunder__",
    '{"key": [1, 2, 3], "nested": {"a": null}}',
    "café naïve résumé",
    "é",  # e + combining acute accent
    "🚀👩‍💻🇯🇵",
    "東京は晴れ",
    "مرحبا بالعالم",
    "<|endoftext|>",
    "\x00\x01 control chars",
]


def test_corpus_is_pinned() -> None:
    # Changing the corpus silently changes every fallback count. Make it loud.
    assert corpus_sha256() == "c96bbab8ed22afbdbf8f7ba5ecd174625a4b3f9eec0d18483056e02d6bec4e65"


@pytest.mark.parametrize("text", EDGE_CASES)
def test_pretokenizer_is_lossless(text: str) -> None:
    assert "".join(pretokenize(text)) == text


@pytest.mark.parametrize("text", EDGE_CASES)
def test_bpe_round_trip(bpe: ByteLevelBPE, text: str) -> None:
    ids = bpe.encode(text)
    assert bpe.decode(ids) == text
    assert bpe.count(text) == len(ids)
    assert all(0 <= i < bpe.vocab_size for i in ids)


def test_training_is_deterministic() -> None:
    a = ByteLevelBPE.train(TRAINING_CORPUS, vocab_size=400)
    b = ByteLevelBPE.train(TRAINING_CORPUS, vocab_size=400)
    assert a.merges == b.merges
    assert len(a.merges) == 400 - 256


def test_fallback_vocab_and_known_encoding(bpe: ByteLevelBPE) -> None:
    assert len(bpe.merges) == 461  # training stops when no pair occurs twice
    assert bpe.encode("Hello world") == [72, 579, 349, 298, 294, 108, 100]
    assert bpe.count("The model reads tokens, not words.") == 10


def test_merges_compress_common_text(bpe: ByteLevelBPE) -> None:
    text = "The context window includes the system prompt and every message."
    assert bpe.count(text) < len(text.encode()) / 3


def test_emoji_and_cjk_fall_back_to_bytes(bpe: ByteLevelBPE) -> None:
    # The corpus has no emoji/CJK, so each UTF-8 byte is its own token.
    assert bpe.count("🚀") == 4
    assert bpe.count("東京") == 6
    # Individual tokens hold partial UTF-8 sequences -- not decodable alone.
    first = bpe.token_bytes(bpe.encode("🚀")[0])
    with pytest.raises(UnicodeDecodeError):
        first.decode("utf-8")


def test_trailing_space_costs_a_token(bpe: ByteLevelBPE) -> None:
    assert bpe.count(" tokens") == 1
    assert bpe.count("tokens ") == 2


def test_numbers_are_chunked_to_three_digits() -> None:
    assert pretokenize("1234567") == ["123", "456", "7"]


def test_train_rejects_small_vocab() -> None:
    with pytest.raises(ValueError):
        ByteLevelBPE.train("abc", vocab_size=10)


def test_invalid_merge_table_rejected() -> None:
    with pytest.raises(TokenizerError):
        ByteLevelBPE({(1, 2): 300})


def test_unknown_token_id(bpe: ByteLevelBPE) -> None:
    with pytest.raises(TokenizerError):
        bpe.token_bytes(10**6)


def test_auto_falls_back_when_tiktoken_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    import tiktoken

    def boom(name: str) -> None:
        raise ConnectionError(f"blocked download of {name}")

    monkeypatch.delenv("M01_TOKENIZER", raising=False)
    monkeypatch.setattr(tiktoken, "get_encoding", boom)
    tk._cached_tiktoken.cache_clear()
    try:
        tok = get_tokenizer("auto")
        assert tok.name.startswith("bpe-local")
        with pytest.raises(TokenizerError):
            get_tokenizer("tiktoken")
    finally:
        tk._cached_tiktoken.cache_clear()


def test_env_override_pins_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("M01_TOKENIZER", "bpe")
    assert get_tokenizer("auto").name.startswith("bpe-local")


def test_tiktoken_adapter_when_available() -> None:
    try:
        tok = get_tokenizer("tiktoken", "o200k_base")
    except TokenizerError:
        pytest.skip("tiktoken encoding not downloadable in this environment")
    text = "Hello <|endoftext|> 🚀"
    assert tok.decode(tok.encode(text)) == text


def test_wordpiece_greedy_longest_match() -> None:
    wp = WordPieceTokenizer(["token", "tok", "##en", "##s", "##izer", "un", "##able", "."])
    assert wp.tokenize("tokens") == ["token", "##s"]
    assert wp.tokenize("Tokenizer.") == ["token", "##izer", "."]
    # One unmatched character turns the whole word into [UNK].
    assert wp.tokenize("tokenz") == ["[UNK]"]
    assert wp.tokenize("x" * 200) == ["[UNK]"]


def test_wordpiece_requires_vocab() -> None:
    with pytest.raises(ValueError):
        WordPieceTokenizer([])
