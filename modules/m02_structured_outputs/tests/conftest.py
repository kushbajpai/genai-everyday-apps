"""Make ``src/`` (the package) and ``labs/`` (offline fixtures) importable; build shared payloads."""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any

import pytest

MODULE_DIR = Path(__file__).resolve().parent.parent
for sub in ("src", "labs"):
    path = str(MODULE_DIR / sub)
    if path not in sys.path:
        sys.path.insert(0, path)


@pytest.fixture(autouse=True)
def _no_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Belt and braces: no test may reach the network with real credentials."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


@pytest.fixture
def report_payload() -> dict[str, Any]:
    """A valid FinancialReport payload (fresh deep copy per test)."""
    from report_fixtures import CORRECT

    return copy.deepcopy(CORRECT["report_01_expense_report"])


@pytest.fixture
def invoice_payload() -> dict[str, Any]:
    """A valid InvoiceBatch payload (fresh deep copy per test)."""
    from invoice_fixtures import CORRECT

    return copy.deepcopy(CORRECT["email_01_cloud_hosting"])
