"""Make ``src/`` importable and keep every test offline."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture(autouse=True)
def _no_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Guarantee no test can accidentally reach the real API."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
