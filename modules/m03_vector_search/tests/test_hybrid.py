"""HybridSearchEngine behaviour, edge cases and the 10k-document latency budget."""

from __future__ import annotations

import os
import statistics
import time
from collections.abc import Sequence

import numpy as np
import pytest

from m03_vector_search import (
    Document,
    EngineNotIndexedError,
    HashingEmbedder,
    HybridSearchConfig,
    HybridSearchEngine,
    reciprocal_rank_fusion,
)
from m03_vector_search.dataset import generate_error_logs


class ZeroEmbedder:
    """Degenerate embedder: every vector is zero."""

    dim = 8

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return np.zeros((len(texts), self.dim), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return np.zeros(self.dim, dtype=np.float32)


class UnnormalizedEmbedder:
    """Returns vectors with wildly different magnitudes."""

    dim = 2

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return np.array([[float(len(t)), 1.0] for t in texts], dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return np.array([1.0, 1.0], dtype=np.float32)


def test_empty_and_whitespace_queries(log_engine: HybridSearchEngine) -> None:
    assert log_engine.search("") == []
    assert log_engine.search("   \n\t") == []
    assert log_engine.search_dense("") == []
    assert log_engine.search_sparse("") == []
    assert log_engine.search("connection refused", top_k=0) == []


def test_stopword_only_query_returns_nothing(log_engine: HybridSearchEngine) -> None:
    assert log_engine.search("the of and") == []


def test_search_before_index_raises() -> None:
    with pytest.raises(EngineNotIndexedError):
        HybridSearchEngine(HashingEmbedder(dim=32)).search("x")


def test_empty_corpus() -> None:
    engine = HybridSearchEngine(HashingEmbedder(dim=32))
    engine.index([])
    assert engine.search("anything") == []


def test_exact_id_is_top_hit(log_engine: HybridSearchEngine) -> None:
    hits = log_engine.search("TXN-48213-QZ", top_k=3)
    assert "TXN-48213-QZ" in hits[0].text
    assert hits[0].sparse_rank == 1 and hits[0].dense_rank == 1
    assert hits[0].score == pytest.approx(2 / 61, rel=1e-5)


def test_ranks_are_contiguous_and_scores_descending(log_engine: HybridSearchEngine) -> None:
    hits = log_engine.search("database connection refused", top_k=10)
    assert [h.rank for h in hits] == list(range(1, 11))
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_vectorized_fusion_matches_reference_rrf(log_engine: HybridSearchEngine) -> None:
    pool = log_engine.config.candidate_pool
    for query in ["certficate expired", "connection refused", "OOMKilled exit code 137", "ORA-00942"]:
        sparse = [h.id for h in log_engine.search_sparse(query, pool)]
        dense = [h.id for h in log_engine.search_dense(query, pool)]
        ref = reciprocal_rank_fusion({"sparse": sparse, "dense": dense}, k=60, top_n=10)
        got = log_engine.search(query, top_k=10)
        assert [h.id for h in got] == [r.doc_id for r in ref], query
        for g, r in zip(got, ref, strict=True):
            assert g.score == pytest.approx(r.score, rel=1e-5)
            assert g.sparse_rank == r.ranks.get("sparse")
            assert g.dense_rank == r.ranks.get("dense")


def test_rrf_k_override_changes_scores(log_engine: HybridSearchEngine) -> None:
    a = log_engine.search("certficate expired", top_k=5, rrf_k=60)
    b = log_engine.search("certficate expired", top_k=5, rrf_k=1)
    assert a[0].score == pytest.approx(1 / 61 + 1 / 63, rel=1e-5)  # bm25 #1 + dense #3
    assert b[0].score > a[0].score
    with pytest.raises(ValueError):
        log_engine.search("x", rrf_k=-1)


def test_weights_can_disable_a_retriever(log_engine: HybridSearchEngine) -> None:
    only_sparse = log_engine.search("certficate expired", top_k=3, weights={"dense": 0.0})
    assert all(h.dense_rank is None for h in only_sparse)
    assert [h.id for h in only_sparse] == [h.id for h in log_engine.search_sparse("certficate expired", 3)]
    with pytest.raises(ValueError):
        log_engine.search("x", weights={"dense": -1.0})


class ScriptedEmbedder:
    """Maps known texts to fixed 2-d vectors; every query embeds to [0, 1]."""

    dim = 2
    table = {"beta": [0.0, 1.0], "alpha": [1.0, 0.0]}

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return np.array([self.table[t] for t in texts], dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return np.array([0.0, 1.0], dtype=np.float32)


def test_exact_tie_uses_first_seen_order_like_reference() -> None:
    # Corpus order puts "beta" first, so an index-based tie-break would be wrong.
    engine = HybridSearchEngine(ScriptedEmbedder())
    engine.index([Document(id="b", text="beta"), Document(id="a", text="alpha")])
    hits = engine.search("alpha", top_k=2)  # BM25 -> [a]; dense -> [b] (a has cos 0, filtered)
    ref = reciprocal_rank_fusion({"sparse": ["a"], "dense": ["b"]}, k=60)
    assert [h.id for h in hits] == [r.doc_id for r in ref] == ["a", "b"]
    assert hits[0].score == hits[1].score


def test_zero_vector_embedder_falls_back_to_bm25() -> None:
    docs = [Document(id=f"d{i}", text=t) for i, t in enumerate(["disk full ENOSPC", "deadlock detected", "disk ok"])]
    engine = HybridSearchEngine(ZeroEmbedder())
    engine.index(docs)
    assert engine.dense_scores("disk") is None
    assert engine.search_dense("disk") == []
    hits = engine.search("ENOSPC disk")
    assert hits[0].id == "d0" and hits[0].dense_rank is None


def test_unnormalized_embeddings_are_renormalized() -> None:
    docs = [Document(id="long", text="x" * 50), Document(id="short", text="x")]
    engine = HybridSearchEngine(UnnormalizedEmbedder())
    engine.index(docs)
    scores = engine.dense_scores("anything")
    assert scores is not None and np.all(scores <= 1.0 + 1e-6)
    assert engine.search_dense("q", 1)[0].id == "short"  # [1,1] is closer in angle to [1,1] than [50,1]


def test_config_and_input_validation() -> None:
    with pytest.raises(ValueError):
        HybridSearchConfig(rrf_k=-5)
    with pytest.raises(ValueError):
        HybridSearchConfig(sparse_weight=0.0, dense_weight=0.0)
    with pytest.raises(ValueError):
        HybridSearchConfig(candidate_pool=0)
    with pytest.raises(TypeError):
        HybridSearchEngine(object())  # type: ignore[arg-type]
    engine = HybridSearchEngine(HashingEmbedder(dim=16))
    with pytest.raises(ValueError):
        engine.index([Document(id="a", text="x"), Document(id="a", text="y")])


@pytest.fixture(scope="module")
def engine_10k() -> HybridSearchEngine:
    docs = [r.to_document() for r in generate_error_logs(10_000, seed=11)]
    engine = HybridSearchEngine(HashingEmbedder(dim=1024))
    engine.index(docs)
    return engine


def _measure(engine: HybridSearchEngine, queries: list[str], rounds: int) -> tuple[float, float]:
    samples: list[float] = []
    for _ in range(rounds):
        for q in queries:
            t0 = time.perf_counter()
            hits = engine.search(q, top_k=10)
            samples.append((time.perf_counter() - t0) * 1000)
            assert len(hits) == 10
    samples.sort()
    return statistics.median(samples), samples[int(0.95 * (len(samples) - 1))]


def test_latency_10k_documents(engine_10k: HybridSearchEngine) -> None:
    """p50 and p95 must be under budget (default 10 ms, env M03_LATENCY_BUDGET_MS).

    Shared CI runners have noisy neighbours, so the measurement is repeated up
    to three times and the best attempt is judged: a genuinely slow
    implementation fails every attempt; a transient CPU spike does not.
    """
    budget_ms = float(os.environ.get("M03_LATENCY_BUDGET_MS", "10"))
    queries = [
        "database connection refused",
        "OOMKilled exit code 137",
        "TXN-48213-QZ",
        "certificate expired",
        "kafka leader not available",
        "no space left on device",
    ]
    assert len(engine_10k) == 10_000
    for q in queries:
        engine_10k.search(q)  # warm-up: token-feature caches, allocator
    attempts = []
    for _ in range(3):
        p50, p95 = _measure(engine_10k, queries, rounds=20)
        attempts.append((p50, p95))
        print(f"\n10k-doc hybrid search latency: p50={p50:.2f} ms p95={p95:.2f} ms")
        if p50 < budget_ms and p95 < budget_ms:
            return
    pytest.fail(f"latency over {budget_ms} ms in all attempts: {attempts}")
