"""Put ../src on sys.path and provide shared fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

MODULE_DIR = Path(__file__).resolve().parent.parent
SRC = MODULE_DIR / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

SAMPLE_REPO = MODULE_DIR / "labs" / "sample_repo"
ISSUE_FILE = MODULE_DIR / "labs" / "data" / "issue_1234.json"


@pytest.fixture(scope="session")
def sample_repo() -> Path:
    return SAMPLE_REPO


@pytest.fixture()
def sales_db(tmp_path: Path) -> Path:
    from m09_multi_agent_mcp.sales_db import seed_database

    return seed_database(tmp_path / "sales.db")


@pytest.fixture()
def issue():
    import json

    from m09_multi_agent_mcp.triage.models import IssueReport

    raw = json.loads(ISSUE_FILE.read_text())
    return IssueReport(
        issue_id=str(raw["number"]), source=raw["source"], title=raw["title"], body=raw["body"], labels=raw["labels"]
    )
