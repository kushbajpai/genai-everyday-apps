"""Shared fixtures. Inserts ../src into sys.path so the package imports without installation."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

MODULE_DIR = Path(__file__).resolve().parent.parent
SRC = MODULE_DIR / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from m04_enterprise_rag.chunking import MarkdownStructureChunker  # noqa: E402
from m04_enterprise_rag.embeddings import HashingEmbedder  # noqa: E402
from m04_enterprise_rag.ingestion import load_markdown  # noqa: E402
from m04_enterprise_rag.models import Chunk, Document  # noqa: E402
from m04_enterprise_rag.retrieval_eval import RetrievalProbe, load_probes  # noqa: E402
from m04_enterprise_rag.vectorstore import InMemoryVectorStore  # noqa: E402

POLICY_PATH = MODULE_DIR / "labs" / "data" / "aldermoor_travel_expense_policy.md"
PROBES_PATH = MODULE_DIR / "labs" / "data" / "policy_probes.json"


@pytest.fixture(scope="session")
def policy_doc() -> Document:
    return load_markdown(POLICY_PATH, doc_id="fin-pol-014")


@pytest.fixture(scope="session")
def probes() -> list[RetrievalProbe]:
    return load_probes(PROBES_PATH)


@pytest.fixture(scope="session")
def structure_chunks(policy_doc: Document) -> list[Chunk]:
    return MarkdownStructureChunker().split(policy_doc)


@pytest.fixture()
def embedder() -> HashingEmbedder:
    return HashingEmbedder()


@pytest.fixture()
def memory_store(embedder: HashingEmbedder) -> InMemoryVectorStore:
    return InMemoryVectorStore(embedder.dimension)
