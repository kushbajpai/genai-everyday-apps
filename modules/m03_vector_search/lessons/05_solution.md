# Benchmark Solution: HybridSearchEngine and Its Test Harness

This is the reference solution to the lesson 4 assignment: `src/m03_vector_search/hybrid.py` plus the pytest harness under `tests/`. It builds on the primitives from lesson 2 (`BM25Index`, `top_k_indices`, the `Embedder` protocol). Run it yourself:

```bash
cd /path/to/repo
python -m pytest modules/m03_vector_search/tests -q
python -m pytest modules/m03_vector_search/tests/test_hybrid.py -k latency -s
```

Expected: `58 passed`, and the latency test prints a line like `10k-doc hybrid search latency: p50=0.88 ms p95=1.10 ms`. The exact numbers depend on your machine.

## Architecture of the Solution

```python
from __future__ import annotations

import logging
import time
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .bm25 import BM25Index, BM25Params
from .embedders import Embedder, FittableEmbedder
from .vector_math import EPSILON, matvec, top_k_indices

logger = logging.getLogger(__name__)
```

The engine owns exactly two precomputed structures:

```text
            index(documents)
                  |
     +------------+-------------+
     v                          v
 BM25Index (sparse, CSC)    _embeddings (dense)
   term_ptr  int64[V+1]       float32[n, d], C-contiguous,
   doc_idx   int32[nnz]       rows L2-normalized (zero rows stay 0)
   weights   float32[nnz]
     |                          |
     +-------------+------------+
                   v
          search(query, top_k, rrf_k, weights)
```

All the expensive work (tokenizing the corpus, IDF, length normalization, embedding, normalizing) happens once in `index()`. A query does O(postings of query terms) work for BM25 and one `n × d` mat-vec for dense. Everything else is O(candidate_pool).

## Validated Configuration and Result Models

```python
class Document(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str = Field(min_length=1)
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)
```

```python
class HybridSearchConfig(BaseModel):
    """Tunable knobs, validated once at construction."""

    model_config = ConfigDict(frozen=True)

    rrf_k: float = Field(default=60.0, ge=0.0, description="RRF rank constant k")
    candidate_pool: int = Field(default=100, ge=1, description="top-C taken from each retriever before fusion")
    sparse_weight: float = Field(default=1.0, ge=0.0)
    dense_weight: float = Field(default=1.0, ge=0.0)
    min_dense_score: float = Field(
        default=0.0, ge=-1.0, le=1.0, description="dense candidates must have cosine strictly above this"
    )
    bm25: BM25Params = Field(default_factory=BM25Params)

    @model_validator(mode="after")
    def _some_weight(self) -> HybridSearchConfig:
        if self.sparse_weight == 0.0 and self.dense_weight == 0.0:
            raise ValueError("at least one of sparse_weight / dense_weight must be > 0")
        return self
```

```python
class SearchHit(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    score: float = Field(description="fused RRF score")
    rank: int = Field(ge=1)
    sparse_rank: int | None = None
    dense_rank: int | None = None
    sparse_score: float | None = None
    dense_score: float | None = None
    text: str
```

Why Pydantic at this boundary:

- **Fail at construction, not at query time.** `HybridSearchConfig(rrf_k=-5)` raises immediately. The `model_validator` rejects the one cross-field mistake that per-field constraints cannot catch: both weights set to 0, which would make every search return nothing.
- **`frozen=True`.** A config shared across threads cannot be mutated underneath a running query. To change it, build a new config, which is also easy to log and diff.
- **Optional per-retriever fields on `SearchHit`.** `dense_rank=None` is information: it tells the caller the document came only from BM25. This is FR-8, explainability, and the lab's `[bm25 #r, dense #r]` annotations are built from it.

## Index Build: Defensive Normalization

```python
    def __init__(self, embedder: Embedder, config: HybridSearchConfig | None = None) -> None:
        if not isinstance(embedder, Embedder):
            raise TypeError("embedder must implement the Embedder protocol")
        self.embedder = embedder
        self.config = config or HybridSearchConfig()
        self._docs: list[Document] = []
        self._bm25: BM25Index | None = None
        self._embeddings: NDArray[np.float32] = np.empty((0, embedder.dim), dtype=np.float32)
        self._rank_weights_cache: dict[tuple[float, int], NDArray[np.float32]] = {}
```

```python
    def index(self, documents: Sequence[Document]) -> None:
        """(Re)build both indexes. Replaces any previous corpus."""
        ids = [d.id for d in documents]
        if len(set(ids)) != len(ids):
            raise ValueError("document ids must be unique")
        texts = [d.text for d in documents]
        t0 = time.perf_counter()
        if isinstance(self.embedder, FittableEmbedder) and texts:
            self.embedder.fit(texts)
        emb = self.embedder.embed_documents(texts) if texts else np.empty((0, self.embedder.dim), np.float32)
        if emb.shape != (len(texts), self.embedder.dim):
            raise ValueError(f"embedder returned shape {emb.shape}, expected {(len(texts), self.embedder.dim)}")
        # Re-normalize defensively: a provider that forgets to normalize would
        # silently turn cosine into dot product and bias toward long documents.
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        emb = np.where(norms > EPSILON, emb / np.maximum(norms, EPSILON), 0.0)
        embeddings = np.ascontiguousarray(emb, dtype=np.float32)
        bm25 = BM25Index(texts, self.config.bm25)
        # Swap all three together: a failure above leaves the old corpus intact.
        self._embeddings, self._bm25, self._docs = embeddings, bm25, list(documents)
        logger.info("indexed %d documents in %.2fs", len(texts), time.perf_counter() - t0)
```

Design decisions:

- **`isinstance(embedder, Embedder)`** uses the `@runtime_checkable` protocol. Passing the wrong object fails at construction.
- **Capability detection for `fit`.** Only a `FittableEmbedder` gets `fit(texts)` called. The Voyage and sentence-transformers embedders have no corpus statistics, so the engine never assumes they do.
- **Shape check.** A provider that silently drops an empty string would shift every subsequent row by one, and every result after it would be wrong. The check turns that silent corruption into a loud error.
- **Re-normalization with `np.where`.** Rows with norm above `EPSILON` are divided by their norm. Zero rows stay zero. `np.maximum(norms, EPSILON)` keeps the division itself finite even in the branch `np.where` discards, so NumPy emits no warnings.
- **All-or-nothing swap.** The new embedding matrix and BM25 index are built into locals and assigned together in a single statement at the end. If the embedder raises halfway through (a network error, say), searches keep serving the previous corpus consistently. One caveat: `fit()` has already updated the hashing embedder's IDF by that point, so after a failed rebuild, query vectors are weighted with the new statistics. A fully transactional version would fit a *copy* of the embedder and swap it in as well.

## Per-Retriever Scoring and Candidate Selection

```python
    def dense_scores(self, query: str) -> NDArray[np.float32] | None:
        """Cosine scores, or None if the query embeds to the zero vector."""
        self._require_index()
        q = np.asarray(self.embedder.embed_query(query), dtype=np.float32)
        norm = float(np.linalg.norm(q))
        if norm < EPSILON:
            return None
        return matvec(self._embeddings, q / norm)
```

```python
    def _ranked(self, scores: NDArray[np.float32] | None, threshold: float) -> NDArray[np.intp]:
        """Top-C indices with score strictly above ``threshold``, best-first."""
        if scores is None or scores.size == 0:
            return np.empty(0, dtype=np.intp)
        top = top_k_indices(scores, self.config.candidate_pool)
        return top[scores[top] > threshold]
```

`dense_scores` returns `None`, not a zero array, for a zero query embedding. This distinction is what makes zero vectors safe. With a zero array, `_ranked` would see `n` documents all scoring 0.0. With the default `min_dense_score = 0.0` they would be filtered out anyway, but a user who sets `min_dense_score=-1` would get the first 100 documents in index order presented as "semantic matches". Returning `None` removes that ambiguity.

`_ranked` is where FR-5 lives. `top_k_indices` performs the O(n) argpartition, and the boolean mask `scores[top] > threshold` drops non-matches *after* selection. That operates on C = 100 elements, not on n.

## Vectorized RRF Fusion

```python
    def _rrf_weights(self, k: float, n: int) -> NDArray[np.float32]:
        """1 / (k + rank) for rank = 1..n, cached per (k, n)."""
        key = (k, n)
        cached = self._rank_weights_cache.get(key)
        if cached is None:
            cached = (1.0 / (k + np.arange(1, n + 1, dtype=np.float64))).astype(np.float32)
            self._rank_weights_cache[key] = cached
        return cached
```

```python
    def search(
        self,
        query: str,
        top_k: int = 10,
        *,
        rrf_k: float | None = None,
        weights: Mapping[str, float] | None = None,
    ) -> list[SearchHit]:
        """Hybrid search: BM25 + dense candidates fused with RRF.

        Args:
            query: free-text query; empty/whitespace returns ``[]``.
            top_k: number of fused results.
            rrf_k: per-call override of the RRF constant (default: config).
            weights: optional {"sparse": w, "dense": w} per-call override.
        """
        bm25 = self._require_index()
        if top_k <= 0 or not query.strip() or bm25.n_docs == 0:
            return []
        k = self.config.rrf_k if rrf_k is None else float(rrf_k)
        if k < 0:
            raise ValueError("rrf_k must be >= 0")
        w_sparse = float((weights or {}).get("sparse", self.config.sparse_weight))
        w_dense = float((weights or {}).get("dense", self.config.dense_weight))
        if w_sparse < 0 or w_dense < 0:
            raise ValueError("weights must be non-negative")

        sparse = bm25.score(query) if w_sparse > 0 else None
        dense = self.dense_scores(query) if w_dense > 0 else None
        sparse_idx = self._ranked(sparse, 0.0)
        dense_idx = self._ranked(dense, self.config.min_dense_score)
        if sparse_idx.size == 0 and dense_idx.size == 0:
            return []

        n = bm25.n_docs
        fused = np.zeros(n, dtype=np.float32)
        sparse_rank = np.zeros(n, dtype=np.int32)  # 0 = absent
        dense_rank = np.zeros(n, dtype=np.int32)
        if sparse_idx.size:
            fused[sparse_idx] += w_sparse * self._rrf_weights(k, sparse_idx.size)
            sparse_rank[sparse_idx] = np.arange(1, sparse_idx.size + 1)
        if dense_idx.size:
            fused[dense_idx] += w_dense * self._rrf_weights(k, dense_idx.size)
            dense_rank[dense_idx] = np.arange(1, dense_idx.size + 1)

        candidates = np.union1d(sparse_idx, dense_idx)
        # Tie-break exactly like reciprocal_rank_fusion: score, #lists, best rank,
        # then first-seen order (sparse list first, then dense-only documents).
        n_lists = (sparse_rank[candidates] > 0).astype(np.int32) + (dense_rank[candidates] > 0)
        big = np.int32(np.iinfo(np.int32).max)
        best = np.minimum(
            np.where(sparse_rank[candidates] > 0, sparse_rank[candidates], big),
            np.where(dense_rank[candidates] > 0, dense_rank[candidates], big),
        )
        first_seen = np.where(
            sparse_rank[candidates] > 0, sparse_rank[candidates], sparse_idx.size + dense_rank[candidates]
        )
        order = np.lexsort((first_seen, best, -n_lists, -fused[candidates]))[:top_k]

        hits: list[SearchHit] = []
        for r, i in enumerate(candidates[order], start=1):
            sr, dr = int(sparse_rank[i]), int(dense_rank[i])
            hits.append(
                SearchHit(
                    id=self._docs[i].id,
                    score=float(fused[i]),
                    rank=r,
                    sparse_rank=sr or None,
                    dense_rank=dr or None,
                    sparse_score=float(sparse[i]) if sr and sparse is not None else None,
                    dense_score=float(dense[i]) if dr and dense is not None else None,
                    text=self._docs[i].text,
                )
            )
        return hits
```

The fusion step in detail:

```text
sparse_idx = [17, 4, 90]          rrf_w = [1/61, 1/62, 1/63]
dense_idx  = [ 4, 17, 55]

fused[sparse_idx] += w_s * rrf_w  -> fused[17]=1/61  fused[4]=1/62  fused[90]=1/63
fused[dense_idx]  += w_d * rrf_w  -> fused[4]+=1/61  fused[17]+=1/62 fused[55]=1/63

candidates = union1d(sparse_idx, dense_idx) = [4, 17, 55, 90]   (sorted, unique)
lexsort keys (last = primary): -fused, -n_lists, best_rank, doc_index
```

Points worth defending in a code review:

- **Fancy-index `+=` is safe here** because `sparse_idx` contains unique indices (it comes from argpartition), and so does `dense_idx`. They are added in two separate statements, so a document present in both lists is accumulated correctly.
- **The `(k, n)` weight cache.** `1/(k + arange(1, C+1))` is recomputed only when `k` or the list length changes. Per-call `rrf_k` overrides each get their own cache entry.
- **Tie-break parity with the reference.** The `lexsort` keys reproduce the ordering of `reciprocal_rank_fusion` exactly: score, then number of lists, then best rank, then first-seen order. The reference iterates the sparse list first, so the engine encodes first-seen as `sparse_rank` for BM25 candidates and `len(sparse_list) + dense_rank` for dense-only ones. Corpus index would be the tempting shortcut, but it gives a different order for a BM25-only #1 and a dense-only #1 (an exact tie). `test_exact_tie_uses_first_seen_order_like_reference` pins that case, and `test_vectorized_fusion_matches_reference_rrf` checks ids, scores and per-retriever ranks on four real queries.
- **float32 accumulation.** Fused scores are float32. Two RRF sums that are mathematically equal (rank (1,2) and rank (2,1)) are computed as `a + b` and `b + a`, which IEEE-754 addition guarantees to be bitwise equal. The tie survives and the tie-break decides.
- **Graceful degradation.** `weights={"dense": 0}` skips the embedding call entirely (`dense = None`), so the engine keeps working when the embedding provider is down.

## The Test Harness: What Each Suite Proves

```text
tests/
  conftest.py            sys.path + session fixtures (400-doc corpus, shared engine)
  test_vector_math.py    formulas, oracle agreement, identities, zero vectors, NaN, top-k
  test_bm25.py           hand-computed BM25, saturation, b=0, OOV, exact-ID, tokenizer
  test_rrf.py            hand-computed RRF at k=0/2/60, weights, ties, duplicates, validation
  test_vector_index.py   metric semantics, growth, brute-force agreement, zero rows, atomic add
  test_embedders.py      determinism across PYTHONHASHSEED, typo robustness, lazy imports, Voyage mock
  test_dataset.py        generator determinism, JSONL round-trip, shipped data == generator
  test_hybrid.py         edge cases, reference-RRF parity, k override, weights, 10k latency
```

The fixtures build the 400-document engine **once per session**, so the whole suite runs in about 4 seconds, latency benchmark included.

```python
@pytest.fixture(scope="session")
def log_engine(log_documents: list[Document]) -> HybridSearchEngine:
    engine = HybridSearchEngine(HashingEmbedder(dim=1024))
    engine.index(log_documents)
    return engine
```

## Hand-Computed Fixtures: Norms, BM25 and RRF

Mathematical tests should assert numbers you computed on paper, not numbers you copied from the implementation's output.

```python
def test_known_values() -> None:
    assert py_l2_norm([3.0, 4.0]) == 5.0
    assert float(l2_norm(np.array([3.0, 4.0]))) == pytest.approx(5.0)
    assert py_dot([1, 2, 3], [4, 5, 6]) == 32.0
    expected = 32.0 / (math.sqrt(14.0) * math.sqrt(77.0))
    assert py_cosine_similarity([1, 2, 3], [4, 5, 6]) == pytest.approx(expected)
    assert cosine_similarity([1, 2, 3], [4, 5, 6]) == pytest.approx(expected)
    assert cosine_similarity([1, 0], [0, 1]) == 0.0
    assert cosine_similarity([1, 0], [-1, 0]) == pytest.approx(-1.0)
    assert euclidean_distance([0, 0], [3, 4]) == pytest.approx(5.0)
```

```python
def test_zero_vectors_do_not_produce_nan() -> None:
    m = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 2.0]], dtype=np.float32)
    out = normalize(m)
    assert np.all(np.isfinite(out))
    np.testing.assert_array_equal(out[0], 0.0)
    assert float(np.linalg.norm(out[1])) == pytest.approx(1.0)
    assert cosine_similarity([0, 0, 0], [1, 2, 3]) == 0.0
    assert py_cosine_similarity([0.0, 0.0], [0.0, 0.0]) == 0.0
    sims = cosine_similarity_matrix(np.zeros(3), m)
    np.testing.assert_array_equal(sims, 0.0)
```

```python
def test_hand_computed_scores() -> None:
    # N=3, doc lengths 2,3,1 -> avgdl=2; df(cat)=2 -> idf = ln(1 + 1.5/2.5) = ln(1.6)
    index = BM25Index(["cat dog", "cat cat mouse", "bird"])
    idf = math.log(1.6)
    # doc0: tf=1, dl=2: 1*2.2 / (1 + 1.2*(0.25 + 0.75*1)) = 2.2/2.2 = 1
    # doc1: tf=2, dl=3: 2*2.2 / (2 + 1.2*(0.25 + 0.75*1.5)) = 4.4/3.65
    expected = np.array([idf * 1.0, idf * 4.4 / 3.65, 0.0])
    np.testing.assert_allclose(index.score("cat"), expected, rtol=1e-6)
    assert index.idf[index.vocab["bird"]] == pytest.approx(math.log(1 + 2.5 / 1.5))
    assert index.avgdl == pytest.approx(2.0)
```

The BM25 fixture spells out the arithmetic in comments. `N = 3`, document lengths are 2, 3 and 1, so `avgdl = 2`. `df(cat) = 2` gives `IDF = ln(1 + 1.5/2.5) = ln 1.6`. Document 1 has `tf = 2` and `|D| = 3`, so the TF part is `2·2.2 / (2 + 1.2·(0.25 + 0.75·1.5)) = 4.4/3.65`. Anyone can check this test with a calculator.

```python
def test_hand_computed_k60() -> None:
    fused = reciprocal_rank_fusion({"bm25": ["A", "B", "C"], "dense": ["B", "C", "D"]}, k=60)
    expected = {
        "B": 1 / 62 + 1 / 61,  # 0.032522
        "C": 1 / 63 + 1 / 62,  # 0.031002
        "A": 1 / 61,  # 0.016393
        "D": 1 / 63,  # 0.015873
    }
    assert [h.doc_id for h in fused] == ["B", "C", "A", "D"]
    for h in fused:
        assert h.score == pytest.approx(expected[h.doc_id], rel=1e-12)
    assert fused[0].ranks == {"bm25": 2, "dense": 1}
    assert fused[2].ranks == {"bm25": 1}
```

```python
def test_k_controls_consensus_vs_top_heavy() -> None:
    rankings = {"bm25": ["A", "B", "C"], "dense": ["D", "C", "B"]}
    # k=0: A = D = 1.0 beat B = C = 1/2 + 1/3. Tie A/D broken by first-seen.
    top_heavy = reciprocal_rank_fusion(rankings, k=0)
    assert [h.doc_id for h in top_heavy] == ["A", "D", "B", "C"]
    assert top_heavy[0].score == pytest.approx(1.0)
    assert top_heavy[2].score == pytest.approx(1 / 2 + 1 / 3)
    # k=60: consensus wins; B and C both 1/62 + 1/63 > 1/61.
    consensus = reciprocal_rank_fusion(rankings, k=60)
    assert [h.doc_id for h in consensus][:2] == ["B", "C"]
    assert consensus[0].score == pytest.approx(1 / 62 + 1 / 63)
```

The second RRF test is the most important one for understanding `k`. It uses the *same* two rankings at `k=0` and `k=60`, and the winner flips from "a retriever's #1" (A, D) to "the documents both retrievers agree on" (B, C).

## Edge-Case and Equivalence Tests

```python
class ZeroEmbedder:
    """Degenerate embedder: every vector is zero."""

    dim = 8

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return np.zeros((len(texts), self.dim), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return np.zeros(self.dim, dtype=np.float32)
```

```python
def test_zero_vector_embedder_falls_back_to_bm25() -> None:
    docs = [Document(id=f"d{i}", text=t) for i, t in enumerate(["disk full ENOSPC", "deadlock detected", "disk ok"])]
    engine = HybridSearchEngine(ZeroEmbedder())
    engine.index(docs)
    assert engine.dense_scores("disk") is None
    assert engine.search_dense("disk") == []
    hits = engine.search("ENOSPC disk")
    assert hits[0].id == "d0" and hits[0].dense_rank is None
```

A test double is about six lines, because `Embedder` is a structural protocol, not a base class.

```python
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
```

This is the **reference-versus-optimized** pattern. The readable `reciprocal_rank_fusion` from lesson 2 is the specification. The vectorized code inside `search()` is the implementation. The test feeds both the same candidate lists and requires identical ids, scores (to 1e-5, the float32 tolerance) and per-retriever ranks. Whenever you optimize the hot path later, this test tells you whether you changed behavior.

```python
def test_deterministic_across_processes_with_different_hash_seeds(module_root: Path) -> None:
    code = (
        "import sys, json; sys.path.insert(0, sys.argv[1]);"
        "from m03_vector_search import HashingEmbedder;"
        "v = HashingEmbedder(dim=64).embed_query('deadlock detected SQLSTATE 40P01');"
        "print(json.dumps([round(float(x), 6) for x in v]))"
    )
    outs = []
    for seed in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        res = subprocess.run(
            [sys.executable, "-c", code, str(module_root / "src")], capture_output=True, text=True, env=env, check=True
        )
        outs.append(json.loads(res.stdout))
    assert outs[0] == outs[1]
```

This test catches the `hash()` mistake described in lesson 2. It is cheap (two subprocess runs) and it guards an invariant that no single-process test can see.

## The 10k-Document Latency Benchmark

```python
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
```

```python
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
```

Decisions:

- **What is timed.** The full public `search()` call, including query tokenization, query embedding, both retrievers, fusion and Pydantic object construction. Timing only the mat-vec would make the budget meaningless.
- **Warm-up.** The first call pays one-off costs: the token-feature `lru_cache` fills and the allocator grows its pools. Production services warm up too. Benchmarks that include cold starts measure the wrong thing.
- **p50 and p95, not the mean.** One 20 ms GC pause hardly moves the mean of 120 samples but is exactly what a user feels. p95 is the contract.
- **Best of three attempts.** On shared CI runners a neighbor's CPU spike can push a single measurement window over budget. A genuinely slow implementation fails all three attempts. Transient noise does not. (Retries hide noise, not design flaws. The BLAS oversubscription problem described below failed all three attempts, which is exactly the behavior you want.)
- **The budget comes from an environment variable** (`M03_LATENCY_BUDGET_MS`), so a slower CI fleet can relax it explicitly and visibly, without editing the test.

Measured on the development container (4 vCPU, NumPy 2.x) over 10,000 documents with 1024-d embeddings: **p50 ≈ 1–2.3 ms, p95 ≈ 1.5–2.8 ms**. The higher figures were taken with other CPU-heavy jobs running at the same time. That is at least 3.5× headroom under the budget, even under contention.

The benchmark also earned its keep during development. The first version scored with `self._embeddings @ q`. Idle it measured p50 0.8 ms. Under a load average of 4 on 4 cores it measured **p50 8–12 ms and p95 16–21 ms, failing all three attempts**. The cause was OpenBLAS spawning threads for each `sgemv` that then competed with the other processes for cores. Switching to the single-threaded `np.vecdot` (`vector_math.matvec`) brought the same loaded machine back to p95 2.8 ms. Without a latency test that runs on every commit, that regression would only have shown up in production, on the busiest hosts.

## Extending the Solution

With the reference solution green, natural next steps (several are lesson 4 stretch goals) are:

| Extension | Where it plugs in | Watch out for |
|---|---|---|
| Metadata pre-filter | Boolean mask applied to `sparse`/`dense` scores *before* `_ranked` | Set masked scores to `-inf`, not 0, for dense |
| Cross-encoder / LLM re-rank of the top 20 | After `search()` | Latency: re-rankers cost 50–500 ms. Run them on the fused top-k only |
| HNSW for 1M+ docs | Replace `self._embeddings @ q` with an ANN query returning top-C | Recall loss. Keep exact search as an offline oracle |
| Persisting the index | `np.save` the arrays plus a JSON manifest (embedder model ID, dim, BM25 params) | Refuse to load an index whose embedder ID differs |
| Query embedding cache | `functools.lru_cache` around `embed_query` for cloud embedders | Cache key must include the model ID |

Module 4 (Enterprise RAG) builds on this engine directly. Chunking strategies decide what a "document" is. Re-ranking fixes the negation blind spot you saw in the lab. And the fused top-k becomes the context you pass to `claude-opus-5-5`.
