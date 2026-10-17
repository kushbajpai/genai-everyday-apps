"""Pytest configuration: make ``src/`` importable and provide shared fixtures."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from m08_graph_orchestration.refund import CustomerRefundGraph  # noqa: E402


@pytest.fixture(autouse=True)
def _no_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests must never reach the network, even if the developer exported a key."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    return tmp_path / "refund-data"


@pytest.fixture
def refund_service(data_dir: Path) -> Iterator[CustomerRefundGraph]:
    svc = CustomerRefundGraph.from_sqlite(str(data_dir))
    svc.tools.orders.seed()
    yield svc
