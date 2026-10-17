"""Test configuration: make ``src/`` importable and pin the deterministic tokenizer."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from m01_token_mechanics.tokenizers import ByteLevelBPE, get_tokenizer  # noqa: E402


@pytest.fixture(autouse=True)
def _no_network_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests must never reach the real API, even on a developer machine with a key."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("M01_TOKENIZER", "bpe")


@pytest.fixture(scope="session")
def bpe() -> ByteLevelBPE:
    tok = get_tokenizer("bpe")
    assert isinstance(tok, ByteLevelBPE)
    return tok
