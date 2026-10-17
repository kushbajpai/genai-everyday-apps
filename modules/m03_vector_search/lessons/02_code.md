# Building the Retrieval Primitives in NumPy

This lesson walks through the code under `src/m03_vector_search/` block by block. Everything shown here is the real code, copied from the package. It covers the vector math, the tokenizer, the `Embedder` protocol and its three implementations, the BM25 index, the in-memory vector index and the reference RRF function. Lesson 5 puts them together into `HybridSearchEngine`.

```text
src/m03_vector_search/
  vector_math.py    dot / norm / cosine / L2, pure Python + NumPy, top-k selection
  text.py           tokenizer for technical text (compound IDs + parts)
  embedders.py      Embedder protocol, HashingEmbedder, SentenceTransformer, Voyage
  bm25.py           Okapi BM25 over precomputed CSC postings
  vector_index.py   InMemoryVectorIndex (cosine / dot / L2, amortized growth)
  rrf.py            reference Reciprocal Rank Fusion
  hybrid.py         HybridSearchEngine (lesson 5)
  dataset.py        deterministic error-log corpus generator
```

## Vector Math: Pure Python as the Oracle, NumPy for Production

The module keeps two implementations of every formula. The `py_*` functions are written directly from the equations in lesson 1, and they act as the **oracle** the tests compare the NumPy versions against:

```python
def py_dot(a: Sequence[float], b: Sequence[float]) -> float:
    """Dot product: sum_i a_i * b_i."""
    _check_same_length(a, b)
    return math.fsum(x * y for x, y in zip(a, b, strict=True))
```

```python
def py_l2_norm(a: Sequence[float]) -> float:
    """Euclidean (L2) norm: sqrt(sum_i a_i^2)."""
    return math.sqrt(math.fsum(x * x for x in a))
```

```python
def py_cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """cos(theta) = (a . b) / (||a|| * ||b||); 0.0 if either vector is zero."""
    _check_same_length(a, b)
    na, nb = py_l2_norm(a), py_l2_norm(b)
    if na < EPSILON or nb < EPSILON:
        return 0.0
    # Clamp: floating-point error can push the ratio to 1.0000000002.
    return max(-1.0, min(1.0, py_dot(a, b) / (na * nb)))
```

Design decisions:

- **`math.fsum`** instead of `sum`. It tracks partial sums exactly, so the oracle is more accurate than the code it checks. An oracle that has rounding errors of its own makes for poor tests.
- **Clamping to [-1, 1].** Floating-point error can produce `1.0000000002`. Any code that later calls `acos()` would raise a domain error.
- **Zero-vector policy.** Return `0.0` instead of dividing by zero. Lesson 1 explains why NaN is the worst possible outcome inside a ranking.

The NumPy layer validates input once at the edge (`as_float_array` rejects NaN and inf) so that the hot paths can trust their arrays:

```python
def as_float_array(x: ArrayLike, *, dtype: type[np.floating] = np.float32) -> FloatArray:
    """Convert to a finite floating array or raise ``VectorMathError``."""
    arr = np.asarray(x, dtype=dtype)
    if not np.all(np.isfinite(arr)):
        raise VectorMathError("input contains NaN or infinity")
    return arr
```

```python
def l2_norm(x: ArrayLike, axis: int = -1) -> FloatArray:
    """Row-wise L2 norm (``axis=-1``) of a vector or matrix."""
    arr = as_float_array(x)
    return np.sqrt(np.einsum("...i,...i->...", arr, arr, dtype=np.float64)).astype(arr.dtype)
```

```python
def normalize(x: ArrayLike) -> FloatArray:
    """L2-normalize a vector or each row of a matrix.

    Zero rows stay zero (they are *not* divided by zero), so a degenerate
    embedding scores 0.0 against everything instead of producing NaN.
    """
    arr = as_float_array(x)
    norms = l2_norm(arr)
    safe = np.where(norms < EPSILON, 1.0, norms).astype(arr.dtype)
    out = arr / safe[..., np.newaxis] if arr.ndim > 1 else arr / safe
    return out.astype(arr.dtype, copy=False)
```

`l2_norm` uses `einsum("...i,...i->...")`, which computes row-wise squared norms in one pass without materializing `x**2`, and it accumulates in `float64`. `normalize` works on a single vector or a whole matrix. It replaces zero norms with 1.0 *before* dividing, so a zero row stays exactly zero instead of becoming `0/0 = NaN`.

## Matrix Forms: One Query Against Every Row

Retrieval never compares one vector to one vector. It compares one query to *n* rows. These are the vectorized forms:

```python
def cosine_similarity_matrix(query: ArrayLike, matrix: ArrayLike) -> FloatArray:
    """Cosine similarity of one query vector against every row of ``matrix``.

    Shape: ``query (d,)``, ``matrix (n, d)`` -> ``(n,)``. Zero rows score 0.0.
    """
    q = normalize(query)
    m = normalize(matrix)
    if m.ndim != 2 or q.ndim != 1 or m.shape[1] != q.shape[0]:
        raise VectorMathError(f"incompatible shapes: query {q.shape}, matrix {m.shape}")
    return np.clip(m @ q, -1.0, 1.0)
```

```python
def squared_euclidean_matrix(query: ArrayLike, matrix: ArrayLike) -> FloatArray:
    """Squared L2 distance from ``query`` to each row, via the expansion

    ||x - q||^2 = ||x||^2 + ||q||^2 - 2 x.q

    which turns n subtractions of d-vectors into one matrix-vector product.
    Clamped at 0 because cancellation can yield tiny negatives.
    """
    q = as_float_array(query)
    m = as_float_array(matrix)
    if m.ndim != 2 or q.ndim != 1 or m.shape[1] != q.shape[0]:
        raise VectorMathError(f"incompatible shapes: query {q.shape}, matrix {m.shape}")
    row_sq = np.einsum("ij,ij->i", m, m)
    d2 = row_sq + float(q @ q) - 2.0 * (m @ q)
    return np.maximum(d2, 0.0)
```

`squared_euclidean_matrix` is the expansion `||x - q||^2 = ||x||^2 + ||q||^2 - 2 x·q` from lesson 1. The naive `np.linalg.norm(matrix - query, axis=1)` allocates a temporary `(n, d)` array, which is 40 MB for 10k × 1024 float32, on *every* query. The expansion does one mat-vec and a few vector operations. The `np.maximum(d2, 0.0)` clamp is required: when `x == q`, cancellation can produce `-3e-7`.

Every engine in this module routes its hot mat-vec through one helper:

```python
def matvec(matrix: NDArray[np.float32], vector: NDArray[np.float32]) -> NDArray[np.float32]:
    """Row-wise dot products ``matrix @ vector`` without multi-threaded BLAS.

    ``matrix @ vector`` dispatches to BLAS ``sgemv``, which OpenBLAS/MKL run on
    every core. For a single query that is a few hundred microseconds of work, and
    on a busy host (other services, parallel test workers) the thread hand-off
    *oversubscribes* the CPU: we measured a 10k x 1024 mat-vec go from 0.5 ms
    to 8 ms under load. ``np.vecdot`` is a SIMD ufunc that runs on the calling
    thread only: ~1.7 ms in both conditions. Predictable tail latency beats a
    faster best case, and request-level parallelism belongs to the web server.
    """
    return np.vecdot(matrix, vector)
```

This is a decision made from measurement, not taste. `matrix @ vector` calls BLAS `sgemv`, and OpenBLAS spreads it over every core. On an idle machine that is the fastest option (about 0.5 ms for 10,000 × 1,024). While this module was being built, the same test suite ran beside several other CPU-heavy jobs on a 4-core container. The BLAS threads then fought those jobs for cores, and the mat-vec jumped to about 8 ms, with hybrid search p95 above 15 ms. That is a budget failure caused entirely by **thread oversubscription**. `np.vecdot` (NumPy ≥ 2.0) is a SIMD-vectorized ufunc that runs only on the calling thread. It took about 1.7 ms idle *and* under load. For a latency SLO the stable p95 wins. Scale throughput with more worker processes, not with BLAS threads inside each request. (If you do want BLAS for batch queries, a `Q > 1` mat-mat, cap its threads with `threadpoolctl` or `OPENBLAS_NUM_THREADS`.)

## Top-k Selection with argpartition

```python
def top_k_indices(scores: NDArray[np.floating], k: int, *, largest: bool = True) -> NDArray[np.intp]:
    """Indices of the ``k`` best scores, sorted best-first, in O(n + k log k).

    ``np.argpartition`` does an introselect (O(n)) to find the k best in
    arbitrary order; only those k are then fully sorted. A full ``argsort``
    is O(n log n) and dominates latency once n reaches the tens of thousands.
    Ties inside the selected set are broken by ascending index so results are
    deterministic.
    """
    n = scores.shape[0]
    if k <= 0 or n == 0:
        return np.empty(0, dtype=np.intp)
    keyed = -scores if largest else scores
    if k >= n:
        candidates = np.arange(n)
    else:
        candidates = np.argpartition(keyed, k - 1)[:k]
    # lexsort: last key is primary -> sort by score, then by index.
    order = np.lexsort((candidates, keyed[candidates]))
    return candidates[order]
```

This function is where the "sub-10 ms" constraint is won or lost:

```text
np.argsort(scores)[:k]           O(n log n)   sorts 10,000 items to keep 10
np.argpartition(scores, k-1)[:k] O(n)         introselect: k best, unordered
+ sort those k                   O(k log k)   negligible for k << n
```

Two subtleties:

1. `argpartition(keyed, k - 1)` guarantees that position `k-1` holds the element that would be there after a full sort, with everything smaller to its left. Slicing `[:k]` therefore gives the k best, in no particular order.
2. **Determinism.** `np.lexsort((candidates, keyed[candidates]))` sorts by score and then by index, so ties are broken the same way on every run. Without this, two documents with the same BM25 score (common with templated logs) can swap places between runs.

## Tokenizing Technical Text

```python
from __future__ import annotations

import re
from collections.abc import Iterator

#: Compound tokens: alphanumerics joined by - _ . : / (IDs, IPs, paths, codes).
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_.:/][a-z0-9]+)*")
_PART_RE = re.compile(r"[a-z0-9]+")

STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
        "in", "into", "is", "it", "its", "of", "on", "or", "that", "the", "this", "to",
        "was", "were", "will", "with", "while", "after", "before", "during", "when",
    }
)  # fmt: skip
```

```python
def iter_tokens(text: str, *, keep_stopwords: bool = False) -> Iterator[str]:
    """Yield normalized tokens: compound tokens followed by their parts."""
    for match in _TOKEN_RE.finditer(text.lower()):
        tok = match.group(0)
        parts = _PART_RE.findall(tok)
        if len(parts) == 1:
            if keep_stopwords or tok not in STOPWORDS:
                yield tok
            continue
        yield tok
        for part in parts:
            if keep_stopwords or part not in STOPWORDS:
                yield part
```

The regex `[a-z0-9]+(?:[-_.:/][a-z0-9]+)*` treats `ora-00942`, `txn-48213-qz`, `10.0.4.17:5432` and `txn_id` as **single compound tokens**. For each compound it then also emits the alphanumeric parts. The trade-offs:

| Choice | Benefit | Cost |
|---|---|---|
| Emit compound | Exact-ID query `TXN-48213-QZ` matches exactly one posting list; IDF is very high | Slightly larger vocabulary |
| Emit parts too | `ora error` still matches `ORA-00942` | Inflates document length (BM25 `|D|`) a little |
| Keep negations | "no timeout" keeps its `no` token | — |
| Trailing `.` not joined | `failed.` → `failed` (the separator must be followed by alnum) | — |

Lowercasing is right for logs. If your IDs are case-sensitive (Base64, S3 keys), keep a second, case-preserving field.

## The Embedder Protocol

```python
@runtime_checkable
class Embedder(Protocol):
    """Anything that turns text into fixed-width, L2-normalized float32 vectors."""

    @property
    def dim(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> Float32Array: ...

    def embed_query(self, text: str) -> Float32Array: ...
```

```python
@runtime_checkable
class FittableEmbedder(Embedder, Protocol):
    """An embedder that learns corpus statistics (e.g. IDF) before use."""

    def fit(self, texts: Sequence[str]) -> None: ...
```

Why a `Protocol` rather than an abstract base class:

- **Structural typing.** Any object with `dim`, `embed_documents` and `embed_query` qualifies, including test doubles that are just a few lines long (`ZeroEmbedder` in the tests). Nothing needs to inherit from anything.
- **`@runtime_checkable`** lets the engine check `isinstance(embedder, Embedder)` at construction, so a wrong object fails at startup, not on the first query. Runtime checks only verify that the attributes *exist*, not their signatures. Mypy covers the rest.
- **Separate `embed_query` / `embed_documents`.** Asymmetric models (Voyage, E5, BGE) embed the two differently. A single `embed()` method would make it easy to get this wrong.
- **`FittableEmbedder`** is a capability, not a requirement. The engine calls `fit()` only on embedders that have it.

## HashingEmbedder: A Deterministic Local Model

```python
def _stable_hash(feature: str) -> int:
    """64-bit hash that is stable across processes.

    Python's built-in ``hash(str)`` is salted per process (PYTHONHASHSEED), so
    an index built in one process would be garbage in the next. BLAKE2b is in
    the standard library and fast for short strings.
    """
    return int.from_bytes(hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest(), "little")
```

`hash("abc")` gives a different value in every Python process unless `PYTHONHASHSEED` is fixed. A hashing embedder built on it would produce an index that is garbage after the next restart. BLAKE2b with an 8-byte digest is stable, ships in the standard library and is fast. `tests/test_embedders.py` runs two subprocesses with different hash seeds and asserts identical vectors.

```python
    def _compute_token_features(self, token: str) -> tuple[NDArray[np.intp], NDArray[np.float32]]:
        idx: list[int] = []
        val: list[float] = []
        b, s = self._bucket("w:" + token)
        idx.append(b)
        val.append(s * self._word_weight)
        padded = f"<{token}>"
        lo, hi = self._ngram_range
        grams = [padded[i : i + n] for n in range(lo, hi + 1) for i in range(len(padded) - n + 1)]
        if grams:
            # Split char weight across a token's grams so long tokens don't dominate.
            per_gram = self._char_weight / math.sqrt(len(grams))
            for g in grams:
                b, s = self._bucket("c:" + g)
                idx.append(b)
                val.append(s * per_gram)
        return np.asarray(idx, dtype=np.intp), np.asarray(val, dtype=np.float32)
```

```python
    def _raw_vector(self, text: str) -> Float32Array:
        tokens = tokenize(text)
        vec = np.zeros(self._dim, dtype=np.float32)
        if not tokens:
            return vec
        counts: dict[str, int] = {}
        for t in tokens:
            counts[t] = counts.get(t, 0) + 1
        for tok, tf in counts.items():
            idx, val = self._token_features(tok)
            np.add.at(vec, idx, val * (1.0 + math.log(tf)))
        for t1, t2 in pairwise(tokens):
            b, s = self._bucket(f"b:{t1}_{t2}")
            vec[b] += s * self._bigram_weight
        return vec
```

Design decisions:

- **Signed hashing.** One bit of the hash picks `+1` or `-1`. When two features collide in the same bucket, their contributions cancel *in expectation* instead of always adding up. That keeps inner products approximately unbiased (Weinberger et al., 2009).
- **Character n-grams (3–5) on `<token>`.** The angle brackets mark word boundaries, so `<oom` (a prefix) differs from `oom>` (a suffix). This is what gives typo robustness: `certficate` and `certificate` share most of their trigrams.
- **`char_weight / sqrt(len(grams))`.** A 20-character token has about 50 n-grams. Without this scaling, long tokens (IDs, hostnames) would dominate the vector.
- **Sublinear TF `1 + ln(tf)`.** A word repeated 10 times is not 10 times as important.
- **Per-token cache (`lru_cache`).** Logs reuse a small vocabulary heavily. Caching the hashed features per token means each distinct token is hashed once, not once per occurrence. Building the 10k-document benchmark index takes about 2.5 s on a laptop-class CPU, and embedding a repeated query costs microseconds.
- **`np.add.at`**, not `vec[idx] += val`. When two n-grams of one token hash to the same bucket, fancy-index `+=` keeps only one of the writes. `np.add.at` accumulates both.

```python
    def fit(self, texts: Sequence[str]) -> None:
        """Learn a per-bucket IDF: idf_j = ln((N + 1) / (df_j + 1)) + 1."""
        n = len(texts)
        if n == 0:
            raise ValueError("cannot fit on an empty corpus")
        df = np.zeros(self._dim, dtype=np.float64)
        for text in texts:
            df += self._raw_vector(text) != 0.0
        self._idf = (np.log((n + 1.0) / (df + 1.0)) + 1.0).astype(np.float32)
        logger.info("HashingEmbedder fitted on %d texts (dim=%d)", n, self._dim)
```

`fit()` learns a hashed IDF per bucket, using the smoothed form `ln((N+1)/(df+1)) + 1`. Buckets shared by every document (`error`, the service names) get down-weighted, much as BM25's IDF does on the lexical side. It works at bucket level, not feature level, so it is approximate when features collide. That is acceptable for a teaching embedder and costs only `dim` floats.

## Optional Real Embedders: Lazy Imports and Retries

```python
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", *, batch_size: int = 64) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbeddingError(
                "SentenceTransformerEmbedder requires 'sentence-transformers' "
                "(pip install sentence-transformers)"
            ) from exc
        self._model: Any = SentenceTransformer(model_name)
        self._batch_size = batch_size
        dim = self._model.get_sentence_embedding_dimension()
        if not isinstance(dim, int):
            raise EmbeddingError(f"model {model_name!r} did not report an embedding dimension")
        self._dim = dim
        logger.info("Loaded sentence-transformers model %s (dim=%d)", model_name, dim)
```

The import lives *inside* `__init__`. Importing `m03_vector_search` never pulls in PyTorch, so the tests and the offline labs stay fast and need nothing beyond NumPy. A missing package surfaces as an `EmbeddingError` that says how to fix it. The test fakes the missing package by putting `None` into `sys.modules`.

```python
    def _post(self, texts: list[str], input_type: str) -> Float32Array:
        payload = {"input": texts, "model": self._model, "input_type": input_type, "output_dimension": self._dim}
        last_exc: Exception | None = None
        for attempt in range(1, self._max_retries + 1):
            try:
                resp = self._client.post(self.API_URL, json=payload, headers=self._headers)
            except self._httpx.TransportError as exc:
                last_exc = exc
                logger.warning("Voyage transport error (attempt %d/%d): %s", attempt, self._max_retries, exc)
                continue
            if resp.status_code == 429 or resp.status_code >= 500:
                last_exc = EmbeddingError(f"Voyage HTTP {resp.status_code}: {resp.text[:200]}")
                logger.warning("Voyage retryable status %d (attempt %d)", resp.status_code, attempt)
                continue
            if resp.status_code != 200:
                raise EmbeddingError(f"Voyage HTTP {resp.status_code}: {resp.text[:200]}")
            data = resp.json().get("data")
            if not isinstance(data, list) or len(data) != len(texts):
                raise EmbeddingError("Voyage response has unexpected shape")
            rows = sorted(data, key=lambda d: int(d["index"]))
            mat = np.asarray([r["embedding"] for r in rows], dtype=np.float32)
            if mat.shape != (len(texts), self._dim):
                raise EmbeddingError(f"expected shape {(len(texts), self._dim)}, got {mat.shape}")
            return normalize(mat)
        raise EmbeddingError(f"Voyage request failed after {self._max_retries} attempts") from last_exc
```

Production HTTP client choices:

- **Retry only what is retryable.** `429` and `5xx` responses and transport errors are retried. A `400` is your bug, so it fails immediately (the test asserts exactly one attempt). This sketch retries with no delay. A production deployment adds exponential backoff with jitter. The `max_retries` hook is where that goes.
- **Sort by `index`.** The API returns an index per embedding. Never assume the response order matches the input order.
- **Validate the shape**, then re-normalize. Trust nothing that crosses a network boundary.
- **Injectable `client`.** Tests pass an `httpx.Client(transport=httpx.MockTransport(handler))`. There are no network calls, and no monkeypatching of internals.
- **The key comes from `VOYAGE_API_KEY`**, never from the code.

## BM25 over Precomputed CSC Postings

```python
from __future__ import annotations

import logging
import math
from collections import Counter
from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from .text import tokenize
from .vector_math import top_k_indices

logger = logging.getLogger(__name__)
```

The key insight: in the BM25 formula, everything except "which terms are in the query" depends only on the corpus. So the index precomputes the **full weight for each (term, document) pair** at build time:

```python
    def __init__(
        self,
        texts: Sequence[str],
        params: BM25Params | None = None,
        tokenizer: Callable[[str], list[str]] = tokenize,
    ) -> None:
        self.params = params or BM25Params()
        self._tokenizer = tokenizer
        self.n_docs = len(texts)

        doc_tfs: list[Counter[str]] = []
        doc_len = np.zeros(self.n_docs, dtype=np.float64)
        df: Counter[str] = Counter()
        for i, text in enumerate(texts):
            tf = Counter(tokenizer(text))
            doc_tfs.append(tf)
            doc_len[i] = sum(tf.values())
            df.update(tf.keys())

        self.vocab: dict[str, int] = {term: j for j, term in enumerate(sorted(df))}
        self.avgdl = float(doc_len.mean()) if self.n_docs and doc_len.sum() > 0 else 1.0
        n_terms = len(self.vocab)

        self.idf = np.zeros(n_terms, dtype=np.float64)
        for term, j in self.vocab.items():
            self.idf[j] = math.log(1.0 + (self.n_docs - df[term] + 0.5) / (df[term] + 0.5))

        # Build CSC arrays: bucket postings per term, in document order.
        counts = np.zeros(n_terms + 1, dtype=np.int64)
        for tf in doc_tfs:
            for term in tf:
                counts[self.vocab[term] + 1] += 1
        self.term_ptr = np.cumsum(counts)
        nnz = int(self.term_ptr[-1])
        self.doc_idx = np.empty(nnz, dtype=np.int32)
        raw_tf = np.empty(nnz, dtype=np.float64)
        cursor = self.term_ptr[:-1].copy()
        for i, tf in enumerate(doc_tfs):
            for term, c in tf.items():
                j = self.vocab[term]
                pos = cursor[j]
                self.doc_idx[pos] = i
                raw_tf[pos] = c
                cursor[j] += 1

        k1, b = self.params.k1, self.params.b
        term_of_posting = np.repeat(np.arange(n_terms), np.diff(self.term_ptr))
        norm = k1 * (1.0 - b + b * doc_len[self.doc_idx] / self.avgdl)
        self.weights = (self.idf[term_of_posting] * raw_tf * (k1 + 1.0) / (raw_tf + norm)).astype(np.float32)
        logger.info("BM25Index built: %d docs, %d terms, %d postings", self.n_docs, n_terms, nnz)
```

The construction is a classic two-pass CSC build:

```text
pass 1: count postings per term  -> counts[t+1]  -> cumsum -> term_ptr
pass 2: write each (doc, tf) at cursor[t], cursor[t] += 1

term_ptr: [0, 3, 4, 9, ...]
             |  |  |
term 0 ------+  |  |   postings doc_idx[0:3], weights[0:3]
term 1 ---------+  |   postings doc_idx[3:4]
term 2 ------------+   postings doc_idx[4:9]
```

The final weight computation is a single vectorized expression over all `nnz` postings. `np.repeat(arange(V), diff(term_ptr))` maps each posting back to its term so `idf[term]` can be gathered in one shot.

```python
    def score(self, query: str) -> NDArray[np.float32]:
        """Dense ``(n_docs,)`` score vector for ``query`` (0.0 = no term matched)."""
        scores = np.zeros(self.n_docs, dtype=np.float32)
        for j, qtf in self.query_terms(query).items():
            lo, hi = self.term_ptr[j], self.term_ptr[j + 1]
            # doc_idx is unique within one term's slice, so fancy-index += is safe.
            scores[self.doc_idx[lo:hi]] += self.weights[lo:hi] * qtf
        return scores
```

At query time the cost is proportional to the *total length of the posting lists of the query terms*, not to `n × V`. `scores[doc_idx[lo:hi]] += ...` is safe here because a document appears at most once in a given term's posting slice. (Contrast this with the hashing embedder, where duplicates do occur and `np.add.at` is required.) A term that is not in the vocabulary is simply skipped, so an all-OOV query returns an all-zero vector, and `search()` filters out zero scores.

## InMemoryVectorIndex: Exact Search with Amortized Growth

```python
    def _ensure_capacity(self, extra: int) -> None:
        needed = len(self._ids) + extra
        cap = self._matrix.shape[0]
        if needed <= cap:
            return
        new_cap = max(needed, cap * 2)
        grown = np.zeros((new_cap, self.dim), dtype=np.float32)
        grown[: len(self._ids)] = self._matrix[: len(self._ids)]
        self._matrix = grown
        sq = np.zeros(new_cap, dtype=np.float32)
        sq[: len(self._ids)] = self._sq_norms[: len(self._ids)]
        self._sq_norms = sq
        logger.debug("vector index grown to capacity %d", new_cap)
```

The naive approach is `self.matrix = np.vstack([self.matrix, new_rows])`. That copies the whole matrix on every insert, which is O(n²) over the life of the index. Doubling the capacity gives amortized O(1) appends, the same strategy `list` and `std::vector` use.

```python
    def add(self, ids: Sequence[str], vectors: ArrayLike) -> None:
        """Insert vectors; ids must be new and unique. Atomic: validates first."""
        mat = as_float_array(vectors)
        if mat.ndim == 1:
            mat = mat[np.newaxis, :]
        if mat.ndim != 2 or mat.shape[1] != self.dim:
            raise VectorMathError(f"expected shape (n, {self.dim}), got {mat.shape}")
        if mat.shape[0] != len(ids):
            raise ValueError(f"{len(ids)} ids for {mat.shape[0]} vectors")
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate ids in batch")
        clash = [i for i in ids if i in self._row_of]
        if clash:
            raise ValueError(f"ids already indexed: {clash[:5]}")
        if self.metric is Metric.COSINE:
            mat = normalize(mat)
        self._ensure_capacity(len(ids))
        start = len(self._ids)
        self._matrix[start : start + len(ids)] = mat
        self._sq_norms[start : start + len(ids)] = np.einsum("ij,ij->i", mat, mat)
        for offset, doc_id in enumerate(ids):
            self._row_of[doc_id] = start + offset
        self._ids.extend(ids)
```

`add` **validates everything before mutating anything**: shape, id count, duplicates within the batch, and clashes with existing ids. A failed `add` leaves the index unchanged. For the cosine metric, rows are normalized here, once, so `scores()` is a plain mat-vec.

```python
    def scores(self, query: ArrayLike) -> NDArray[np.float32]:
        """Higher-is-better score of ``query`` against every live row."""
        q = as_float_array(query)
        if q.shape != (self.dim,):
            raise VectorMathError(f"query must have shape ({self.dim},), got {q.shape}")
        live = self._matrix[: len(self._ids)]
        if self.metric is Metric.COSINE:
            return matvec(live, normalize(q))
        if self.metric is Metric.DOT:
            return matvec(live, q)
        d2 = self._sq_norms[: len(self._ids)] + float(q @ q) - 2.0 * matvec(live, q)
        return -np.sqrt(np.maximum(d2, 0.0))
```

All three metrics return **higher-is-better** scores. L2 returns the *negative* distance, so one `top_k_indices(largest=True)` serves every metric. `_sq_norms` is precomputed at insert time, so the L2 path costs the same as dot product.

## Reference Reciprocal Rank Fusion

```python
def reciprocal_rank_fusion(
    rankings: Mapping[str, Sequence[Hashable]],
    *,
    k: float = DEFAULT_RRF_K,
    weights: Mapping[str, float] | None = None,
    top_n: int | None = None,
) -> list[FusedHit]:
    """Fuse several best-first rankings of document ids into one.

    Args:
        rankings: retriever name -> ids ordered best-first.
        k: rank constant, must be >= 0.
        weights: optional retriever name -> non-negative weight (default 1.0).
        top_n: truncate the fused list (None = return all).

    Tie-breaking (deterministic): higher score, then present in more lists,
    then better (smaller) best rank, then first-seen order across rankings in
    the mapping's iteration order.

    Duplicate ids inside one ranking keep their first (best) position; later
    occurrences are ignored and logged.
    """
    if k < 0:
        raise ValueError(f"RRF constant k must be >= 0, got {k}")
    weights = weights or {}
    unknown = set(weights) - set(rankings)
    if unknown:
        raise ValueError(f"weights given for unknown rankings: {sorted(map(str, unknown))}")
    if any(w < 0 for w in weights.values()):
        raise ValueError("weights must be non-negative")

    scores: dict[Hashable, float] = {}
    ranks: dict[Hashable, dict[str, int]] = {}
    first_seen: dict[Hashable, int] = {}

    for name, ranking in rankings.items():
        w = float(weights.get(name, 1.0))
        seen: set[Hashable] = set()
        for position, doc_id in enumerate(ranking, start=1):
            if doc_id in seen:
                logger.warning("duplicate id %r in ranking %r ignored", doc_id, name)
                continue
            seen.add(doc_id)
            if doc_id not in first_seen:
                first_seen[doc_id] = len(first_seen)
            scores[doc_id] = scores.get(doc_id, 0.0) + w / (k + position)
            ranks.setdefault(doc_id, {})[name] = position

    ordered = sorted(
        scores,
        key=lambda d: (-scores[d], -len(ranks[d]), min(ranks[d].values()), first_seen[d]),
    )
    if top_n is not None:
        ordered = ordered[: max(0, top_n)]
    return [FusedHit(doc_id=d, score=scores[d], ranks=dict(ranks[d])) for d in ordered]
```

This is the readable, general-purpose RRF. It takes any number of named rankings of any hashable ids. Its decisions are the ones lesson 1 argued for:

- **Validate up front.** It rejects negative `k`, weights for unknown retrievers and negative weights. A typo like `weights={"dnese": 2}` would otherwise be silently ignored.
- **Duplicates keep their best position.** A buggy retriever that emits the same id twice must not double-count it.
- **A four-level deterministic tie-break.** Score, then number of lists the doc appears in (consensus), then best single rank, then first-seen order. `test_rrf.py::test_tie_break_rules` pins each level down.
- **`FusedHit` is a frozen slotted dataclass**, not a Pydantic model. It is an internal hot-path value. Pydantic is used at the API boundary (`SearchHit`, `HybridSearchConfig`), where validation pays off.

The engine in lesson 5 does *not* call this function on the hot path. It runs a NumPy-vectorized version of the same algorithm, and the tests assert that both produce identical rankings and scores. That pairing, readable reference plus fast production version plus an equivalence test, is a pattern worth copying.
