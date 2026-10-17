"""Lab 1: measure where tokenizers cut text, and what that costs.

Usage:
    python labs/token_boundaries.py                      # deterministic local BPE
    python labs/token_boundaries.py --backend tiktoken   # o200k_base, if downloadable
    python labs/token_boundaries.py --text "your own string"
    python labs/token_boundaries.py --exact               # + count_tokens (needs ANTHROPIC_API_KEY)
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from m01_token_mechanics.tokenizers import Tokenizer, WordPieceTokenizer, get_tokenizer  # noqa: E402

CASES: list[tuple[str, str]] = [
    ("english", "The model reads tokens, not words."),
    ("rare word", "Antidisestablishmentarianism"),
    ("leading space", " tokens"),
    ("no space", "tokens"),
    ("trailing space", "tokens "),
    ("capitalized", "Tokens"),
    ("number 7 digits", "1234567"),
    ("number grouped", "1,234,567"),
    ("float", "3.14159"),
    ("year", "2026"),
    ("code", "def build_payload(prompt: str):"),
    ("indent 4 spaces", "    return x"),
    ("indent tab", "\treturn x"),
    ("whitespace run", "a        b"),
    ("newlines", "a\n\n\nb"),
    ("json", '{"user_id": 12345}'),
    ("accented", "café naïve"),
    ("emoji", "🚀"),
    ("emoji zwj", "👩‍💻"),
    ("flag", "🇯🇵"),
    ("cjk", "東京は晴れ"),
    ("arabic", "مرحبا"),
]


def render_piece(raw: bytes) -> str:
    """Show a token's bytes as text when they are valid UTF-8, else as hex."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return "<" + " ".join(f"{b:02x}" for b in raw) + ">"
    return text.replace("\n", "\\n").replace("\t", "\\t")


def describe(tokenizer: Tokenizer, label: str, text: str) -> tuple[int, str]:
    ids = tokenizer.encode(text)
    if tokenizer.decode(ids) != text:
        raise AssertionError(f"round-trip failed for {label!r}")
    pieces = "|".join(render_piece(tokenizer.token_bytes(i)) for i in ids)
    return len(ids), pieces


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--backend", choices=["bpe", "tiktoken", "auto"], default="bpe")
    parser.add_argument("--text", action="append", help="extra string(s) to analyse")
    parser.add_argument("--exact", action="store_true", help="also call count_tokens")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    tok = get_tokenizer(args.backend)
    cases = CASES + [(f"custom {i}", t) for i, t in enumerate(args.text or [], 1)]
    print(f"backend: {tok.name}")
    print(f"{'case':<16} {'chars':>5} {'bytes':>5} {'tokens':>6}  pieces")
    print("-" * 78)
    for label, text in cases:
        n, pieces = describe(tok, label, text)
        print(f"{label:<16} {len(text):>5} {len(text.encode()):>5} {n:>6}  {pieces}")

    print()
    print("chars/token by category (higher = cheaper):")
    groups = {
        "english prose": "The context window includes the system prompt and every message.",
        "python code": "for attempt in range(settings.max_retries + 1):\n    time.sleep(2 ** attempt)",
        "cjk": "東京は今日とても良い天気です。明日は雨が降るでしょう。",
        "emoji": "🚀🔥✅🎉👍",
    }
    for name, text in groups.items():
        n = len(tok.encode(text))
        print(f"  {name:<14} {len(text):>3} chars -> {n:>3} tokens = {len(text) / n:.2f} chars/token")

    print()
    print("WordPiece (BERT-style) on the same words, tiny vocab:")
    wp = WordPieceTokenizer(["token", "##s", "##izer", "un", "##believ", "##able", "the", "model",
                             "reads", ",", "not", "words", "."])
    for text in ("tokens", "tokenizer", "unbelievable", "The model reads tokens, not words.", "café 🚀"):
        print(f"  {text!r:<38} -> {wp.tokenize(text)}")

    if args.exact:
        return run_exact(tok, cases)
    return 0


def run_exact(tok: Tokenizer, cases: list[tuple[str, str]]) -> int:
    """Compare local estimates with Claude's real counts via count_tokens."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("\n--exact needs ANTHROPIC_API_KEY; skipping exact counts.")
        return 0
    from m01_token_mechanics.client import AnthropicHTTPClient, MessagesRequest
    from m01_token_mechanics.messages import Message

    print("\nexact Claude counts (count_tokens includes ~fixed framing; we subtract a baseline):")
    with AnthropicHTTPClient() as client:
        baseline = client.count_tokens(MessagesRequest(messages=[Message(role="user", content="a")]))
        for label, text in cases:
            exact = client.count_tokens(MessagesRequest(messages=[Message(role="user", content=text)]))
            local = len(tok.encode(text))
            print(f"  {label:<16} local={local:>3}  claude~={exact - baseline + 1:>3}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
