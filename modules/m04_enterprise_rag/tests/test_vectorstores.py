"""Embedder and vector-store contracts (in-memory and Chroma must agree)."""

from __future__ import annotations

import numpy as np
import pytest

from m04_enterprise_rag.chunking import MarkdownStructureChunker
from m04_enterprise_rag.embeddings import Embedder, HashingEmbedder
from m04_enterprise_rag.errors import VectorStoreError
from m04_enterprise_rag.ingestion import IngestionPipeline
from m04_enterprise_rag.models import Chunk, Document
from m04_enterprise_rag.vectorstore import InMemoryVectorStore, VectorStore


def _chunks(n: int) -> list[Chunk]:
    topics = ["lodging cap tier city", "mileage rate electric car", "receipt submission days", "client gift cap"]
    return [
        Chunk(id=f"d#t-{i:03d}", doc_id="d", text=f"{topics[i % 4]} variant {i}", position=i, strategy="t", kind="text")
        for i in range(n)
    ]


def test_hashing_embedder_is_deterministic_and_normalised(embedder: HashingEmbedder) -> None:
    a = embedder.embed_documents(["Lodging cap for Tier 1", "Mileage rate"])
    b = embedder.embed_documents(["Lodging cap for Tier 1", "Mileage rate"])
    assert a.shape == (2, embedder.dimension) and a.dtype == np.float32
    np.testing.assert_array_equal(a, b)
    np.testing.assert_allclose(np.linalg.norm(a, axis=1), 1.0, rtol=1e-5)
    assert isinstance(embedder, Embedder)


def test_hashing_embedder_similarity_tracks_overlap(embedder: HashingEmbedder) -> None:
    q = embedder.embed_query("nightly lodging cap tier 1")
    near = embedder.embed_query("The lodging cap per night in Tier 1 cities")
    far = embedder.embed_query("Cash withdrawals on the corporate card")
    assert float(q @ near) > float(q @ far)


def test_empty_text_does_not_produce_nan(embedder: HashingEmbedder) -> None:
    vec = embedder.embed_query("the of and")
    assert np.all(np.isfinite(vec)) and np.linalg.norm(vec) == pytest.approx(1.0)


def test_memory_store_query_order_filter_and_upsert(embedder: HashingEmbedder, memory_store: InMemoryVectorStore) -> None:
    chunks = _chunks(8)
    memory_store.upsert(chunks, embedder.embed_documents([c.text for c in chunks]))
    assert memory_store.count() == 8 and isinstance(memory_store, VectorStore)
    hits = memory_store.query(embedder.embed_query("electric car mileage rate"), k=3)
    assert hits[0].chunk.text.startswith("mileage rate electric car")
    assert [h.score for h in hits] == sorted([h.score for h in hits], reverse=True)
    filtered = memory_store.query(embedder.embed_query("anything"), k=10, where={"doc_id": "other"})
    assert filtered == []
    # upsert same ids again: no duplicates
    memory_store.upsert(chunks[:2], embedder.embed_documents([c.text for c in chunks[:2]]))
    assert memory_store.count() == 8
    assert [c.id for c in memory_store.get(["d#t-001", "missing"])] == ["d#t-001"]


def test_store_rejects_bad_batches(memory_store: InMemoryVectorStore) -> None:
    chunks = _chunks(2)
    with pytest.raises(VectorStoreError):
        memory_store.upsert(chunks, np.zeros((3, memory_store._dimension), dtype=np.float32))
    with pytest.raises(VectorStoreError):
        memory_store.upsert(chunks, np.full((2, memory_store._dimension), np.nan, dtype=np.float32))
    with pytest.raises(VectorStoreError):
        memory_store.upsert([chunks[0], chunks[0]], np.ones((2, memory_store._dimension), dtype=np.float32))


def test_chroma_matches_in_memory(policy_doc: Document, embedder: HashingEmbedder) -> None:
    pytest.importorskip("chromadb")
    from m04_enterprise_rag.vectorstore import ChromaVectorStore

    chroma = ChromaVectorStore()
    memory = InMemoryVectorStore(embedder.dimension)
    for store in (chroma, memory):
        IngestionPipeline(MarkdownStructureChunker(), embedder, store).ingest([policy_doc])
    assert chroma.count() == memory.count() == 17
    for question in ("electric car mileage rate", "lodging cap tier city rate", "receipt expense report submission"):
        q = embedder.embed_query(question)
        c_hits, m_hits = chroma.query(q, k=3), memory.query(q, k=3)
        # Scores must agree exactly; ids must agree wherever scores are not tied
        # (ANN engines return an arbitrary member of a tie group).
        assert [h.score for h in c_hits] == pytest.approx([h.score for h in m_hits], abs=1e-4)
        for ch, mh in zip(c_hits, m_hits, strict=True):
            if sum(abs(h.score - mh.score) < 1e-4 for h in m_hits) == 1:
                assert ch.chunk == mh.chunk  # full round-trip through Chroma metadata
    tables = chroma.query(embedder.embed_query("rates"), k=20, where={"kind": "table"})
    assert {h.chunk.kind for h in tables} == {"table"} and len(tables) == 3
    chroma.reset()
    assert chroma.count() == 0


def test_ingestion_skips_duplicate_content(embedder: HashingEmbedder, memory_store: InMemoryVectorStore) -> None:
    boiler = "# T\n\n## Legal\n\nThis document is confidential."
    docs = [Document(id="a", title="A", text=boiler), Document(id="b", title="A", text=boiler)]
    report = IngestionPipeline(MarkdownStructureChunker(), embedder, memory_store).ingest(docs)
    assert report.chunks_written == 1 and report.chunks_skipped_duplicate == 1
