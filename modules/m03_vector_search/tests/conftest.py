"""Pytest configuration: make ``src/`` importable and share fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

MODULE_ROOT = Path(__file__).resolve().parent.parent
SRC = MODULE_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from m03_vector_search import Document, HashingEmbedder, HybridSearchEngine  # noqa: E402
from m03_vector_search.dataset import generate_error_logs  # noqa: E402


@pytest.fixture(scope="session")
def module_root() -> Path:
    return MODULE_ROOT


@pytest.fixture(scope="session")
def log_documents() -> list[Document]:
    return [r.to_document() for r in generate_error_logs(400, seed=7)]


@pytest.fixture(scope="session")
def log_engine(log_documents: list[Document]) -> HybridSearchEngine:
    engine = HybridSearchEngine(HashingEmbedder(dim=1024))
    engine.index(log_documents)
    return engine
