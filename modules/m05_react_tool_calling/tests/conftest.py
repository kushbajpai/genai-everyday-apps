"""Pytest configuration: make ``src/`` importable and provide shared fixtures."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

MODULE_DIR = Path(__file__).resolve().parents[1]
SRC = MODULE_DIR / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from m05_react_tool_calling import ToolRegistry  # noqa: E402
from m05_react_tool_calling.tools import InventoryApiClient, MockInventoryService, build_lab_registry  # noqa: E402


@pytest.fixture
def sandbox(tmp_path: Path) -> Path:
    root = tmp_path / "sandbox"
    (root / "notes").mkdir(parents=True)
    (root / "notes" / "request.md").write_text("3x SKU-1001\n2x SKU-1002\n", encoding="utf-8")
    (root / "policy.txt").write_text("Sales tax: 8.25%\n", encoding="utf-8")
    return root


@pytest.fixture
def inventory() -> MockInventoryService:
    return MockInventoryService()


@pytest.fixture
def lab_registry(sandbox: Path, inventory: MockInventoryService) -> Iterator[ToolRegistry]:
    api = InventoryApiClient.with_mock(inventory, sleep=lambda _s: None)
    with build_lab_registry(sandbox, api=api) as registry:
        yield registry
    api.close()
