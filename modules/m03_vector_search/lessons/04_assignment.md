# Assignment: Build a Production-Grade HybridSearchEngine

You are the AI engineer on an observability platform team. On-call engineers paste three kinds of things into the incident console's search box: error strings ("connection refused postgres"), exact identifiers (`TXN-48213-QZ`, `ORA-00942`) and vague descriptions ("pods dying from memory"). The current Elasticsearch BM25 setup fails the third kind, and a pilot with pure vector search failed the second. Your job is a **hybrid retriever**: BM25 and dense cosine similarity, fused with Reciprocal Rank Fusion, served from memory with a **10 ms latency budget over 10,000 documents**.

Build it from scratch with NumPy. No vector database, no `rank_bm25`, no `scipy.sparse`, no search framework.

## Problem Statement and Deliverables

Implement a class `HybridSearchEngine` that:

1. Takes any object that satisfies an `Embedder` protocol (cloud, local or offline) and an immutable, validated configuration.
2. Indexes a corpus of `Document(id, text, metadata)` objects by precomputing a **sparse** BM25 structure and a **dense** L2-normalized `float32` embedding matrix.
3. Scores a query with BM25 and with cosine similarity, takes each retriever's top candidates, and returns an **RRF re-ranked** list with a **configurable rank constant k**.

Deliverables:

| # | Artifact | Notes |
|---|---|---|
| 1 | `hybrid.py` (or a package) | `HybridSearchEngine`, `HybridSearchConfig`, `Document`, `SearchHit` |
| 2 | `bm25.py` | Your own BM25, with documented formula and parameters |
| 3 | `embedders.py` | `Embedder` protocol, an offline deterministic embedder, plus at least one real provider (lazy import) |
| 4 | `tests/` | pytest suite, fully offline, including the latency benchmark |
| 5 | `EVAL.md` *(Production-Ready tier only)* | recall@10 / MRR table for BM25, dense and hybrid at three values of k |

## Functional Requirements

**FR-1 Embedder abstraction.** Define `Embedder` as a `typing.Protocol` with `dim`, `embed_documents(texts) -> (n, dim) float32` and `embed_query(text) -> (dim,) float32`. The engine must accept any conforming object and reject non-conforming ones at construction time.

**FR-2 Index build.** `index(documents)` builds both retrievers in one call and replaces any previous corpus. It must:
- reject duplicate document ids;
- defensively L2-normalize embeddings (and leave zero rows as zero);
- verify that the embedder returned shape `(n, dim)`;
- fit corpus statistics (IDF) when the embedder supports it.

**FR-3 BM25.** Okapi BM25 with configurable `k1` (default 1.2) and `b` (default 0.75), Lucene's non-negative IDF, and per-(term, doc) weights precomputed at index time. Query cost must scale with the length of the posting lists, not with `n × vocabulary`.

**FR-4 Dense retrieval.** Cosine similarity as a single vectorized mat-vec over the normalized matrix. Optionally drop candidates at or below `min_dense_score`.

**FR-5 Candidate selection.** Take each retriever's top-`candidate_pool` (default 100) using `np.argpartition`. No full sort of `n` scores. Exclude BM25 zero scores.

**FR-6 Fusion.** `RRF(d) = Σ_r w_r / (k + rank_r(d))` with 1-based ranks. `k` is set in config and can be overridden per call (`search(query, rrf_k=...)`). Per-retriever weights are configurable, and weight 0 disables a retriever.

**FR-7 Results.** `search(query, top_k)` returns `SearchHit` objects with `id`, `text`, fused `score`, 1-based `rank`, and `sparse_rank`, `dense_rank`, `sparse_score`, `dense_score` (`None` when that retriever did not return the document). Order is fused score descending, with **deterministic tie-breaking**.

**FR-8 Diagnostics.** Expose `search_sparse` and `search_dense`, returning the same `SearchHit` type, so you can explain *why* a document ranked where it did.

## Non-Functional Constraints

- **Python 3.13, fully type-hinted.** Mypy must pass on your source with no `Any` leaking from public signatures.
- **Vectorized NumPy.** No Python loop over documents on the query path. Loops over *query terms* (a handful) and over the final `top_k` results are acceptable.
- **Latency.** p50 **and** p95 of `search(q, top_k=10)` must be under **10 ms** over **10,000 documents** on a laptop-class CPU, with the offline embedder, measured after warm-up and *including query embedding*.
- **Memory.** float32 embeddings; no `(n, d)` temporary allocations per query.
- **Offline tests.** No network or API keys in the tests. Real embedders are imported lazily and never needed by the tests.
- **Determinism.** The same corpus and query produce the same results across processes. Python's salted `hash()` is not allowed in the embedder.
- **Logging, not print.** Use `logging` in library code, with structured exceptions (`EngineNotIndexedError`, `EmbeddingError`, `ValueError` for bad configuration).

## Edge Cases You Must Handle

| Case | Required behavior |
|---|---|
| Empty or whitespace-only query | Return `[]`, no exception |
| `top_k <= 0` | Return `[]` |
| Search before `index()` | Raise `EngineNotIndexedError` |
| Empty corpus (`index([])`) | Searching returns `[]` |
| Query made only of stopwords / OOV terms | BM25 contributes no list. If the query embedding is also zero, return `[]` |
| Embedder returns zero vectors | Dense retriever is skipped and the engine degrades to BM25. No NaN anywhere |
| Embedder returns unnormalized vectors | Re-normalized at index time; cosine stays in [-1, 1] |
| Duplicate document ids | `ValueError` at index time |
| `rrf_k < 0`, negative weights, both weights 0 | `ValueError` (config validation or per-call) |
| Document appears in only one retriever's list | Gets that retriever's contribution only, with the other rank `None` |
| Exact score ties | Deterministic order: fused score, then number of lists, then best rank, then document order |
| Very long documents | BM25 length normalization (`b`) prevents them from dominating |

## Hints and Traps

- **CSC layout.** Store BM25 as `term_ptr`, `doc_idx`, `weights`. Querying one term is then a slice plus `scores[doc_idx[lo:hi]] += weights[lo:hi]`.
- **The `+=` trap.** Fancy-index `+=` drops duplicate indices. It is safe for BM25 postings (unique docs per term) and wrong for feature hashing, where you need `np.add.at`.
- **The argpartition trap.** `np.argpartition(-s, k)` returns the top k *unordered*. Sort those k afterwards, and break ties by index.
- **Don't fuse full rankings.** Fusing all `n` ranks makes the tail noise significant and costs O(n).
- **Precompute `1/(k + rank)`** for ranks 1..C and cache it per `k`.
- **Measure correctly.** Use `time.perf_counter()`, warm up first, take hundreds of samples, and report percentiles.

## Grading Rubric

| Criterion | Pass | Good | Production-Ready |
|---|---|---|---|
| **Correctness: math** | Cosine, dot and L2 correct on simple vectors | Zero-vector policy defined and tested; pure-Python oracle tests | Property tests (random vectors) for identities such as `‖a−b‖² = 2 − 2cos` on unit vectors; NaN/inf rejected at the boundary |
| **Correctness: BM25** | Ranks docs containing query terms above docs that don't | Matches hand-computed scores to 1e-6; `k1`/`b` validated | Precomputed CSC weights; tested TF saturation and `b=0` behavior; tokenizer keeps compound IDs |
| **Correctness: RRF** | Fuses two lists with k = 60 | Hand-computed fixtures for at least 2 values of k; weights; duplicates handled | Vectorized fusion proven equal to a reference implementation; deterministic multi-level tie-break |
| **Edge cases** | Empty query returns `[]` | All rows of the edge-case table handled | Each edge case has a named test; graceful degradation when the embedder fails or returns zeros |
| **Performance** | Works on 10k docs | p50 < 10 ms | p50 **and** p95 < 10 ms with a robust benchmark test (warm-up, percentiles, retries for noisy CI); no per-query `(n, d)` temporaries |
| **Embedder design** | One embedder, hard-coded | Protocol + offline deterministic embedder | Plus lazy-imported real providers with retry/backoff on 429/5xx, no retry on 4xx, mock-transport tests |
| **Code quality** | Runs | Type hints, docstrings, logging | Mypy-clean, Pydantic-validated config, frozen result models, no prints in library code |
| **Evaluation** | — | Qualitative comparison on 5+ queries | `EVAL.md`: 30+ labeled queries, recall@10 and MRR for BM25, dense and hybrid at k ∈ {5, 20, 60}, with a recommendation |

## Stretch Goals

1. **Incremental indexing.** Support `add(documents)` without a full rebuild. Amortized growth of the dense matrix is easy. Keeping BM25 IDF up to date (rebuild periodically, or keep raw tf and recompute weights lazily) is the real design problem.
2. **Metadata pre-filtering.** `search(query, where={"level": "ERROR"})`. Apply a boolean mask *before* top-k selection, never after, or you will return fewer than `top_k` results.
3. **Query embedding cache.** An LRU of `query -> vector` for cloud embedders, where a 100 ms network call dwarfs the 1 ms search.
4. **Batch search.** Accept `Q` queries and use one `(n, d) @ (d, Q)` mat-mat product. Measure the throughput gain against a loop.
5. **Swap brute force for HNSW** (hnswlib) behind the same interface and measure the recall drop against exact search at `ef ∈ {16, 64, 256}`.
