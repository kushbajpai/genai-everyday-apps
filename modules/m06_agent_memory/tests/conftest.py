"""Shared fixtures. Inserts ../src so tests import the package without installing it."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from m06_agent_memory import (  # noqa: E402
    AgentMemoryVault,
    CompactionPolicy,
    RuleBasedMemoryLLM,
    SQLiteMemoryStore,
    VaultConfig,
)


@pytest.fixture(autouse=True)
def _no_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Guarantee the suite never reaches the network."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "memory.db"


@pytest.fixture
def store(db_path: Path):
    s = SQLiteMemoryStore(db_path)
    yield s
    s.close()


@pytest.fixture
def small_policy() -> CompactionPolicy:
    return CompactionPolicy(
        context_budget_tokens=400,
        trigger_ratio=0.8,
        target_ratio=0.5,
        max_summary_ratio=0.25,
        keep_recent_messages=4,
    )


@pytest.fixture
async def vault(db_path: Path, small_policy: CompactionPolicy):
    llm = RuleBasedMemoryLLM()
    v = AgentMemoryVault(db_path, summarizer=llm, extractor=llm, config=VaultConfig(policy=small_policy))
    yield v
    await v.aclose()
