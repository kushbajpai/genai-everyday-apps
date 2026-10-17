# High-Dimensional Embeddings & Native Vector Search: Theory

Module 2 gave you reliable, schema-validated output from a model. That is half of a useful system. The other half is getting the *right context* into the model in the first place. Every retrieval-augmented system, every agent with memory, every "chat with your docs" product depends on one operation: given a query, find the handful of texts out of thousands or millions that matter. This lesson covers the math and engineering behind that operation. It starts with the geometry of embedding spaces, moves through the ways dense retrieval fails, and ends with hybrid search: lexical BM25 and dense vectors combined through Reciprocal Rank Fusion (RRF).

The rest of the module builds all of it from scratch in NumPy, with no vector database. You should understand what a vector database does before you pay for one.

## Embeddings: Meaning as Geometry

An **embedding model** is a function `f: text -> R^d` that maps a string to a fixed-length vector of `d` floating-point numbers, where `d` is typically 384, 768, 1024, 1536 or 3072. It is trained, usually contrastively, so that texts which mean similar things land close together and unrelated texts land far apart.

Contrastive training works like this. The model sees pairs that should match (a question and its answer, a search query and the clicked document, two paraphrases) and a batch of pairs that should not. The loss (InfoNCE is the common choice) pulls the matching pair's vectors together and pushes the non-matching ones apart:

```text
L = -log( exp(sim(q, d+) / tau) / sum_j exp(sim(q, d_j) / tau) )
```

Here `sim` is usually cosine similarity and `tau` is a temperature. The consequence matters for engineering: **the geometry is defined by the training objective and by nothing else.** "Close" means "the kind of pairs this model was trained to call similar". A model trained on web question-answer pairs has never been told that `ORA-00942` and "table or view does not exist" are the same thing, or that `TXN-48213-QZ` and `TXN-48213-QX` are completely different transactions.

Things you need to internalize as an engineer:

- **Embeddings are lossy compressions.** A 1024-float vector cannot hold every detail of a 2,000-token document. It keeps the *gist* the model learned to keep. Exact strings, numbers and rare identifiers are the first things lost.
- **Dimensions are not interpretable.** Dimension 417 does not mean "database-ness". Meaning is spread across all dimensions, and only relative positions (angles, distances) carry information.
- **Vectors from different models are incompatible.** You cannot compare a Voyage vector to a MiniLM vector, and you cannot compare vectors from two *versions* of the same model. Changing the model means re-embedding the whole corpus. Treat the model ID as part of your index schema.
- **Anthropic does not offer an embeddings endpoint.** Production Claude stacks pair Claude with a dedicated embedding provider (Voyage AI is the one Anthropic recommends) or a local model such as sentence-transformers. This module's code hides that choice behind an `Embedder` protocol.

So that the course stays offline and deterministic, the module also ships a `HashingEmbedder`. It hashes words, word bigrams and character n-grams into a fixed-width signed vector, which is the *feature hashing* trick. It is not a neural model and knows no synonyms. Its character n-grams do make it tolerant of typos and morphology, which is roughly what a subword neural model gives you on rare tokens. That makes it a good teaching stand-in, and the lab shows exactly where it works and where it does not.

## Vector Space Mathematics: Dot Product, Cosine, Euclidean Distance

Three measures cover nearly every retrieval system. For vectors `a, b` in `R^d`:

**Dot product (inner product)**

```text
a · b = sum_{i=1..d} a_i * b_i
```

Cost: `d` multiply-adds. Range: unbounded. It grows with *both* the angle between the vectors and their magnitudes.

**L2 (Euclidean) norm**, the length of a vector:

```text
||a||_2 = sqrt( sum_i a_i^2 ) = sqrt( a · a )
```

**Cosine similarity**, the cosine of the angle `theta` between the vectors:

```text
cos(theta) = (a · b) / ( ||a|| * ||b|| )          range [-1, 1]
```

It is 1 for identical direction, 0 for orthogonal (no shared signal) and -1 for opposite. It ignores magnitude completely: `cos(a, 10b) = cos(a, b)`.

**Euclidean (L2) distance**, the straight-line distance:

```text
||a - b||_2 = sqrt( sum_i (a_i - b_i)^2 )          range [0, inf), lower = closer
```

### The identity that ties them together

Expand the squared distance:

```text
||a - b||^2 = ||a||^2 + ||b||^2 - 2 (a · b)
```

If both vectors are **unit length** (`||a|| = ||b|| = 1`), this becomes:

```text
||a - b||^2 = 2 - 2 cos(theta)        and        a · b = cos(theta)
```

So **on the unit sphere, all three measures produce the same ranking.** Dot product equals cosine, and Euclidean distance is a monotonically decreasing function of cosine. This is why nearly every production vector store normalizes at write time and then uses the cheapest operation, a plain dot product, at query time.

The same expansion is also the standard trick for computing distances to a whole matrix at once. Precompute `||x_i||^2` for every stored row once, and then each query needs a single matrix-vector product `X @ q`:

```text
D2 = row_sq_norms + ||q||^2 - 2 * (X @ q)          one BLAS call for all n rows
```

This is how `squared_euclidean_matrix` in `vector_math.py` and the L2 path of `InMemoryVectorIndex` work. Clamp at zero: floating-point cancellation can produce `-1e-7` for identical vectors, and `sqrt` of that is NaN.

### Worked example

Query `q = [1, 1, 0]` against three documents:

| doc | vector | dot | cosine | L2 |
|---|---|---|---|---|
| short_on_topic | [1, 0.9, 0] | 1.900 | 0.9986 | 0.100 |
| long_on_topic | [10, 9, 0] | 19.000 | 0.9986 | 12.042 |
| long_off_topic | [6, 0, 6] | 6.000 | 0.5000 | 7.874 |

- **Dot** puts `long_on_topic` first and also ranks `long_off_topic` *above* `short_on_topic`. Magnitude beats direction.
- **Cosine** calls the two on-topic documents a tie, which they are, since they point the same way.
- **Raw L2** puts `long_on_topic` *last*, because it is far away in absolute terms.

Same vectors, three different rankings. Lab step 1 reproduces this table with `labs/vector_math_demo.py`.

### Complexity and numerics

Brute-force search over `n` vectors of dimension `d` costs `O(n·d)` multiply-adds: 10,000 × 1,024 ≈ 10M FLOPs. A modern CPU core does several GFLOP/s, and the operation is limited by memory bandwidth (40 MB of float32 streamed once). That works out to roughly a millisecond. Use `float32`, not `float64`. It halves memory and bandwidth, and embedding models are not accurate to more than about 3 significant digits anyway. Make sure the matrix is **C-contiguous** so each row is a contiguous cache-friendly span.

## When (and When Not) to Normalize Vectors

Normalizing means dividing a vector by its L2 norm: `a_hat = a / ||a||`. The rule is simple, but its consequences are not.

**Normalize when:**

1. **The embedding model was trained with cosine similarity.** This is true of most sentence-embedding models (sentence-transformers, Voyage, OpenAI's text-embedding-3). Their magnitudes carry no intended signal, or only noise. Normalize once at index time, then use dot product.
2. **You want metric interchangeability.** After normalization, cosine, dot and L2 agree, so you can switch index backends without changing the ranking.
3. **Documents vary greatly in length** and the model's magnitude correlates with length. Unnormalized dot product then quietly prefers long documents, which is a well-known RAG failure where the 40-page appendix wins every query.

**Do not normalize when:**

1. **The model was trained for maximum inner product search (MIPS)** and magnitude is meaningful. Some recommendation models encode popularity or confidence in the norm. Normalizing throws that signal away.
2. **The vectors are not embeddings**, for example raw count vectors where magnitude is the quantity you care about.

**Normalize defensively anyway.** `HybridSearchEngine.index()` re-normalizes whatever the embedder returns. Providers change defaults, people swap models, and a non-normalized vector in a "cosine" index silently turns it into a dot-product index. The check costs one pass over the matrix at build time.

### The zero-vector problem

`cos(a, 0) = (a · 0) / (||a|| * 0) = 0/0`, which is undefined. Zero vectors appear in practice. An empty document embeds to zero in a bag-of-features model, a query that is only stopwords does the same, and some failed API calls return zero-filled rows. The options:

| Policy | Consequence |
|---|---|
| Let NumPy divide by zero | `NaN` enters the score array. `argsort` with NaN produces implementation-defined order. **Silent corruption.** |
| Raise an exception | Correct but brittle. One bad document fails the entire batch index build. |
| **Define cos = 0.0** (this module) | "No evidence of similarity". The document sinks to the bottom of the ranking. Easy to test. |

This module chooses the third policy and enforces it in `normalize()`, which leaves zero rows as zero, and in `cosine_similarity()`, which returns 0.0. At the engine level, a query whose embedding is all zeros skips the dense retriever entirely, rather than ranking every document as an equal 0.0.

## The Geometry of Projection: An ASCII Tour

High-dimensional spaces are hard to picture, so here is the 2-D shadow of what retrieval does. All points sit on the unit circle after normalization. The query is a direction. Retrieval returns the documents within the smallest angle of it.

```text
                         ^ dim 2
                         |
          d3 "TLS cert   |      d1 "connection refused by db-primary"
           expired" *    |    *
                      \  |   /      q = "database connection refused"
                       \ |  /   . *
                        \| / .'      <- theta(q,d1) ~ 12 deg  cos ~ 0.98
       ------------------+------------------------------------> dim 1
                        /|\
                       / | \
                      /  |  \
                     *   |   * d2 "pool healthy: zero refused connections"
          d4 "kafka lag" |       (lexically close to q, semantically the OPPOSITE;
                         |        a bag-of-words model puts it near q anyway)
```

Projection is the second geometric idea you need. The dot product of `d` with a *unit* query `q_hat` is the length of `d`'s shadow on the query direction:

```text
          d
         /|
        / |
       /  |  (component orthogonal to q: ignored by the score)
      /   |
     /    |
    +-----+-----------> q_hat
    |<--->|
   proj = d · q_hat = ||d|| cos(theta)
```

With normalized `d` the shadow length is exactly `cos(theta)`. With unnormalized `d`, a long vector casts a long shadow even at a poor angle. That is the dot-product length bias from the previous topic, shown in a picture.

Three facts about high dimensions that defeat 2-D intuition:

1. **Concentration of distances.** In a high-dimensional space, random vectors are almost all nearly orthogonal. Their cosines cluster tightly around 0 with standard deviation `~1/sqrt(d)`. Real embeddings are not random, but scores in practice still pack into a narrow band, such as 0.15–0.45 for the hashing embedder or 0.3–0.9 for many neural models. **Absolute cosine thresholds therefore do not transfer between models.** "cos > 0.8 means relevant" is a model-specific, corpus-specific calibration, never a universal constant.
2. **Anisotropy.** Many neural models put all their vectors inside a narrow cone, so even unrelated texts score 0.6 or more. Subtracting the corpus mean vector ("centering") or whitening can restore contrast, and most production systems simply rank and never threshold.
3. **Hubness.** Some points end up as nearest neighbors of a disproportionate number of queries. If one generic document ("Introduction") shows up in every result list, you are looking at a hub.

## Limitations of Dense Semantic Search

Dense retrieval is good at paraphrase ("app keeps crashing because RAM runs out" matches "process killed: out of memory"). It has blind spots that are structural, not bugs, and you need to recognize them.

### 1. Out-of-vocabulary acronyms and vendor codes

Neural embedders tokenize into subwords. `ORA-00942` becomes something like `OR`, `A`, `-`, `009`, `42`, a sequence the model saw rarely or never during training. Its embedding is an average over fragments with little learned meaning, so it lands near *other things that look like codes* rather than near "table or view does not exist". Internal acronyms (`PSR`, `BFF`, `OOMK`) are worse: they have no training signal at all, and sometimes they collide with common words (`PR`, `ETA`, `CAT`).

### 2. Exact identifiers

Ticket IDs, transaction IDs, SKUs, error hashes, IP addresses and version strings are opaque by design. `TXN-48213-QZ` and `TXN-48213-QX` differ in one character and refer to unrelated events. A dense model gives them near-identical vectors because they *look* alike, and looking alike is exactly what embeddings measure. When a user pastes an ID, they want that document and only that one. Exact matching (BM25, or a plain inverted index) gets this right by construction.

### 3. Negation blindness

"connection refused" and "zero refused connections, no timeout" share almost all of their content words. Mean-pooled sentence embeddings, and every bag-of-features model, give them high similarity. The negation ("no", "zero", "not") is one small token whose effect is averaged away. Cross-encoders and LLM re-rankers handle negation much better because they attend across the query and document jointly, which is why Module 4 adds a re-ranking stage. BM25 is *also* blind to negation, so hybrid search does not fix this. Know it and design for it: filter on structured fields (`level=ERROR`) wherever the data has them.

### 4. Numbers and ranges

"latency over 5000 ms" will not match "took 12449 ms" in any embedding space. Numbers belong in structured metadata filters, not in vectors.

### 5. Domain shift

A general-purpose model trained on web text has a weak sense of what is close in *your* domain. In a log corpus, `ECONNREFUSED` and `connection refused` should be neighbors. A generic model may or may not agree. Fine-tuning helps, and so does hybrid search, which is much cheaper.

The pattern behind all of these: **dense retrieval maximizes recall on meaning and gives up precision on surface form.** Lexical retrieval makes the opposite trade. That complementarity is the whole argument for hybrid search.

## Lexical Retrieval Refresher: BM25

BM25 (Robertson et al., the "Okapi" weighting family) is the default lexical scorer in Lucene, Elasticsearch, OpenSearch and most search engines. For query `q` and document `D`:

```text
score(q, D) = sum_{t in q} IDF(t) * [ tf(t,D) * (k1 + 1) ] / [ tf(t,D) + k1 * (1 - b + b * |D| / avgdl) ]

IDF(t) = ln( 1 + (N - df(t) + 0.5) / (df(t) + 0.5) )
```

| symbol | meaning |
|---|---|
| `tf(t,D)` | count of term `t` in `D` |
| `df(t)` | number of documents containing `t` |
| `N` | corpus size |
| `|D|`, `avgdl` | document length, and mean document length |
| `k1` (~1.2) | **TF saturation**: the 10th occurrence of a term adds far less than the 1st. As `tf -> inf`, the fraction approaches `k1+1`. |
| `b` (~0.75) | **length normalization**: `b=1` fully penalizes long documents, `b=0` ignores length |

The `+1` inside the IDF log is Lucene's variant. It keeps IDF positive even for terms that appear in more than half the documents. The original formula goes negative there, which makes "more matches" score *lower*.

Why BM25 still matters next to neural models:

- **Exact-match precision.** A term either occurs or it does not. `txn-48213-qz` matches one document.
- **Rare-term emphasis.** IDF strongly favors rare terms, which in logs are the IDs and error codes, exactly what you want.
- **No training, no drift, explainable.** You can say *why* a document scored 17.8.
- **Cheap.** An inverted index touches only documents that contain a query term.

BM25 has blind spots of its own. It has no synonyms ("out of memory" does not match `OOMKilled`). It is sensitive to typos (`certficate` matches nothing). Without a stemmer, morphology breaks it (`refusing` does not match `refused`). And tokenization decides everything. A tokenizer that splits `ORA-00942` into `ora` and `00942` and nothing else loses the compound. This module's tokenizer emits the compound *and* its parts, so both exact and partial queries match.

## Hybrid Search and Reciprocal Rank Fusion

Hybrid search runs a lexical retriever and a dense retriever in parallel and merges their result lists. The hard part is the merge, because the scores live on incompatible scales:

```text
BM25:    17.84, 9.30, 3.98, ...      unbounded, depends on corpus statistics and query length
cosine:  0.486, 0.313, 0.208, ...    [-1, 1], compressed into a narrow model-specific band
```

A naive `alpha * bm25 + (1 - alpha) * cosine` is dominated by whichever scale is larger, and min-max normalization per query is unstable: one outlier rescales everything. **Reciprocal Rank Fusion** avoids the problem by throwing scores away and keeping only ranks (Cormack, Clarke & Buettcher, SIGIR 2009):

```text
RRF(d) = sum_{r in retrievers}  w_r / ( k + rank_r(d) )          rank is 1-based
```

A document missing from a retriever's list contributes 0 for that retriever. `k` is the **rank constant**, 60 in the original paper.

### What k does

The contribution of rank 1 relative to rank 2 is `(k+2)/(k+1)`:

| k | rank-1 weight | rank-2 weight | rank-10 weight | rank1 / rank2 |
|---|---|---|---|---|
| 0 | 1.000 | 0.500 | 0.100 | 2.00x |
| 10 | 0.0909 | 0.0833 | 0.0500 | 1.09x |
| 60 | 0.0164 | 0.0161 | 0.0143 | 1.016x |

- **Small k (0–10): top-heavy.** One retriever's #1 can outrank a document that both retrievers put at #2. Use it when one retriever is highly precise (exact-ID lookups).
- **Large k (60+): consensus.** Being in *both* lists matters more than being first in one. This is the robust default when neither retriever is reliably better.

### Hand-computed example (k = 60)

```text
BM25 ranking : A  B  C
Dense ranking: B  C  D

A: 1/(60+1)            = 0.016393
B: 1/(60+2) + 1/(60+1) = 0.016129 + 0.016393 = 0.032522
C: 1/(60+3) + 1/(60+2) = 0.015873 + 0.016129 = 0.031002
D:            1/(60+3) = 0.015873

Fused: B (0.0325) > C (0.0310) > A (0.0164) > D (0.0159)
```

`B` was not first in BM25, yet it wins because both retrievers agree on it. This exact fixture is a test in `tests/test_rrf.py`.

### The rank-merging algorithm

```text
  query
    |
    +--------------------------+-----------------------------+
    v                          v                             |
 [BM25 over CSC postings]   [embed_query -> E @ q]           |
    | scores (n,)              | cosine (n,)                 |
    v                          v                             |
 argpartition top-C         argpartition top-C               |
 drop score <= 0            drop cos <= min_dense            |
    |                          |                             |
    v                          v                             |
  rank 1: d17  ---+        rank 1: d4   ---+                 |
  rank 2: d4   --+|        rank 2: d17  --+|                 |
  rank 3: d90  -+||        rank 3: d55  -+||                 |
                |||                      |||                 |
                vvv                      vvv                 |
          +-------------------------------------+            |
          | fused[d] += w_s / (k + rank_s(d))   |  <---- k, w_s, w_d (config)
          | fused[d] += w_d / (k + rank_d(d))   |
          +-------------------------------------+
                         |
                         v
   sort by (-fused, -#lists, best rank, doc index)   -> deterministic ties
                         |
                         v
        d4  = 1/62 + 1/61 = 0.03252   [bm25 #2, dense #1]
        d17 = 1/61 + 1/62 = 0.03252   [bm25 #1, dense #2]   (tie -> best rank, then index)
        d55 = 1/63        = 0.01587
        d90 = 1/63        = 0.01587
```

Three design decisions that separate a production RRF from a textbook one:

1. **Candidate pool `C`.** Fuse only each retriever's top-C (50–200), never the full `n`-length ranking. Otherwise thousands of tail documents each pick up `~1/(k+5000)` from every list and blur the result.
2. **Drop non-matches before ranking.** A document with BM25 score 0 did not match any query term. Giving it rank 4,817 rewards it for nothing. Likewise a query that embeds to the zero vector should contribute no dense list at all.
3. **Deterministic tie-breaking.** RRF produces exact ties often (rank (1,2) and rank (2,1) always tie). Without a fixed tie-break, results change between runs, caches miss and tests flake.

### Weighted RRF

Per-retriever weights `w_r` let you lean on BM25 for ID-heavy traffic or on dense for natural-language questions, without touching score scales. Setting `w = 0` turns a retriever off. That is a useful kill switch when the embedding provider is down: the system degrades to BM25 instead of failing.

## Exact Search vs. Vector Databases: Choosing the Architecture

The naive-versus-production contrast in this module is deliberate. This is the decision as it actually looks:

| Corpus size | Recommended | Why |
|---|---|---|
| ≤ 100k vectors | **NumPy brute force** (this module) | Perfect recall, ~1–10 ms, zero infrastructure, trivial to test. |
| 100k – 10M | ANN index (HNSW via FAISS/hnswlib, or pgvector with HNSW) | Sub-linear search, recall ~95–99% after tuning `ef`/`M`. |
| 10M+ or multi-tenant | Managed vector DB / search engine | Sharding, replication, filtering, updates, operations. |

What a vector database actually adds is not "semantic search", which is a matrix multiplication. It adds **approximate indexes** (HNSW graphs, IVF partitions, product quantization), **persistence and replication**, **metadata filtering combined with ANN** (a genuinely hard problem), **concurrent updates/deletes**, and **operational tooling**. If you have none of those problems, you do not need one yet.

Naive versus production, at a glance:

| Concern | Naive | Production (this module) |
|---|---|---|
| Similarity | Python loop computing cosine per doc | One `float32` mat-vec over a C-contiguous matrix |
| Top-k | `sorted(scores)[:k]`, O(n log n) | `np.argpartition`, O(n + k log k) |
| Normalization | At query time, every doc, every query | Once at index time, plus defensive re-normalization |
| BM25 | Loop over docs × terms | Precomputed per-(term, doc) weights in CSC postings, scatter-add per query term |
| Fusion | `alpha*bm25 + (1-alpha)*cos` | Rank-based RRF, candidate pool, deterministic ties |
| Zero vectors / empty query | NaN, crash, or garbage | Defined semantics, tested |
| Embedding provider | Hard-coded SDK call | `Embedder` protocol: offline hashing, local ST, cloud Voyage |

## Production Pitfalls Checklist

- **Model/version drift.** Store the embedding model ID and dimension with the index. Refuse to query an index with a different model.
- **Asymmetric models.** Voyage, E5 and BGE distinguish *query* from *document* inputs (`input_type`, or a `"query: "` prefix). Embedding queries as documents costs several points of recall. This is why the `Embedder` protocol has separate `embed_query` and `embed_documents`.
- **Chunk size.** Embedding a 10-page document as one vector averages away every specific fact. Chunk into roughly 200–500 tokens with overlap. Module 4 goes deep on this.
- **Thresholds.** Do not hard-code "cos > 0.8". Calibrate per model on labeled data, or don't threshold at all and rank.
- **Non-determinism.** `np.argpartition` returns ties in arbitrary order. Python's `hash()` is salted per process (`PYTHONHASHSEED`), so a hashing embedder built on `hash()` produces a different index on every restart. Use a stable hash such as BLAKE2b.
- **Tokenization of technical text.** Keep compound identifiers intact. Do not stopword away negations ("not", "no"), and do not lowercase case-sensitive identifiers when case matters (Base64 IDs).
- **Latency budget.** Measure p95, not the mean, with a warm cache. Include query embedding time. A cloud embedding call (50–200 ms) dwarfs a 1 ms local search, so cache query embeddings for repeated queries.
- **Thread oversubscription.** `matrix @ vector` uses multi-threaded BLAS. Inside a busy web server, or next to other jobs, those threads fight over cores, and tail latency can blow up by 10× (measured in this module: 0.5 ms → 8 ms). For single-query search, prefer single-threaded kernels (`np.vecdot`) and scale with processes.
- **Evaluation.** Hybrid search is not automatically better. Measure recall@k and MRR on a labeled query set for BM25 alone, dense alone and hybrid, at several values of `k`, before you ship.
