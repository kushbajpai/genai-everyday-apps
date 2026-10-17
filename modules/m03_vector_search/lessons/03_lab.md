# Lab: Dense vs. BM25 vs. Hybrid on Technical Error Logs

In this lab you generate a corpus of 400 realistic production error logs, index it with both BM25 and dense vectors, and run queries designed to expose each retriever's blind spots. Then you watch RRF merge the two lists. Finally you confirm the 10 ms latency budget on 10,000 documents.

Every command runs from the module root, fully offline:

```bash
cd modules/m03_vector_search
pip install -r requirements.txt        # numpy, pydantic (httpx optional)
```

All expected output below was captured from real runs. Scores and rankings are deterministic: the dataset is seeded and the embedder hashes with BLAKE2b. Latency numbers will vary with your machine.

## Step 1: Verify the Vector Math by Hand

Before you trust a search engine, verify its geometry. The demo compares dot product, cosine and L2 on the three vectors from lesson 1 (query `[1, 1, 0]`):

```bash
python labs/vector_math_demo.py
```

Expected output:

```text
doc                  dot   cosine      L2  L2(unit)
short_on_topic     1.900   0.9986   0.100    0.0526
long_on_topic     19.000   0.9986  12.042    0.0526
long_off_topic     6.000   0.5000   7.874    1.0000

unit vectors: ||a-b||^2 = 1.0000  2 - 2cos = 1.0000
pure-python cosine agrees: 0.9986
zero vector cosine (defined as 0.0): 0.0
   dot ranking: ['long_on_topic', 'long_off_topic', 'short_on_topic']
cosine ranking: ['long_on_topic', 'short_on_topic', 'long_off_topic']
    l2 ranking: ['short_on_topic', 'long_off_topic', 'long_on_topic']
```

How to read it:

- **dot** ranks `long_off_topic` (a 45° angle away) *above* `short_on_topic` (almost parallel), purely because of magnitude.
- **cosine** gives both on-topic vectors 0.9986. They point in exactly the same direction. They are tied mathematically, and the order you see comes from float32 rounding in the normalized rows. Never build business logic on the order of exact ties.
- **raw L2** ranks `long_on_topic` *last*. After normalization (`L2(unit)` column) the on-topic vectors are tied at 0.0526, and `||a-b||² = 2 - 2cos` holds exactly (1.0 = 1.0 for the 60° pair).
- The zero vector gets cosine 0.0, not NaN.

**Exercise.** Add a fourth document `[0, 0, 0]` to `docs` in the script and run it again. Predict each metric's ranking before you look.

## Step 2: Generate the Error-Log Dataset

```bash
python labs/generate_dataset.py
```

Expected output:

```text
wrote 400 records -> labs/data/error_logs.jsonl
levels: ERROR=290, INFO=46, WARN=64
first: {"id":"LOG-00001","timestamp":"2026-03-14T02:00:51Z","service":"payments-svc","host":"ip-10-0-3-100","level":"ERROR","message":"upstream timed out (110: Connection timed out) while reading response header from 10.0.37.211:443"}
```

The file `labs/data/error_logs.jsonl` is already in the repo. Regenerating it with the default seed reproduces it byte for byte, and `tests/test_dataset.py` enforces that. Each line is a `LogRecord`:

```json
{"id":"LOG-00066","timestamp":"...","service":"payments-svc","host":"...","level":"ERROR",
 "message":"payment declined: do_not_honor txn_id=TXN-48213-QZ amount=1499.00 EUR"}
```

What is in the corpus (`src/m03_vector_search/dataset.py`):

| Family | Example message | Why it is there |
|---|---|---|
| Vendor codes | `ORA-00942: table or view does not exist (sessions) in ledger-db` | Codes a neural tokenizer fragments |
| POSIX errno | `connect ECONNREFUSED 10.1.4.9:5432 while calling db-primary pool` | Acronyms with no natural-language synonym in the text |
| Container kills | `container auth-gateway-2384 OOMKilled: exit code 137` | `OOM` vs. `OOMKilled` vs. "out of memory" |
| Unique IDs | `txn_id=TXN-48213-QZ` and the decoy `TXN-48213-QX` | Exact-ID lookup, near-duplicate IDs |
| Healthy INFO lines | `database connection pool healthy: zero refused connections, no timeout` | Negation blindness |

The document text the engine indexes is `"{level} {service} {message}"`. Metadata such as timestamp and host goes into `Document.metadata`, not into the text, so dates and IPs don't pollute the vectors.

## Step 3: Run the Six Diagnostic Queries

```bash
python labs/compare_search.py
```

The script indexes the corpus, which fits the hashing embedder's IDF and builds the BM25 CSC postings, and then prints the top 3 from BM25, from dense and from hybrid RRF (k = 60) for each query. Hybrid rows show where each hit came from: `[bm25 #r, dense #r]`, with `-` meaning not in that retriever's candidate pool.

Expected output:

```text
indexed 400 docs with hashing embedder (dim=1024), rrf_k=60

=== [exact-id] 'TXN-48213-QZ'
  BM25
    1. LOG-00066 17.8450  ERROR payments-svc payment declined: do_not_honor txn_id=TXN-48213-QZ
    2. LOG-00133  9.3046  ERROR payments-svc chargeback dispute opened for txn_id=TXN-48213-QX (
    3. LOG-00244  3.9838  ERROR inventory-svc payment gateway timeout after 12357 ms txn_id=TXN-
  dense
    1. LOG-00066  0.4860  ERROR payments-svc payment declined: do_not_honor txn_id=TXN-48213-QZ
    2. LOG-00133  0.3128  ERROR payments-svc chargeback dispute opened for txn_id=TXN-48213-QX (
    3. LOG-00181  0.2083  WARN payments-svc HTTP 429 Too Many Requests: rate limit exceeded for
  hybrid (RRF)
    1. LOG-00066  0.0328 [bm25 #1, dense #1]  ERROR payments-svc payment declined: do_not_honor txn_id=TXN-48213-QZ
    2. LOG-00133  0.0323 [bm25 #2, dense #2]  ERROR payments-svc chargeback dispute opened for txn_id=TXN-48213-QX (
    3. LOG-00244  0.0313 [bm25 #3, dense #5]  ERROR inventory-svc payment gateway timeout after 12357 ms txn_id=TXN-

=== [typo] 'certficate expired'
  BM25
    1. LOG-00002  3.0133  WARN auth-gateway JWT validation failed: token expired for user svc-ba
    2. LOG-00003  3.0133  WARN checkout-api JWT validation failed: token expired for user svc-ba
    3. LOG-00048  3.0133  WARN inventory-svc JWT validation failed: token expired for user svc-b
  dense
    1. LOG-00084  0.1434  ERROR order-worker TLS handshake failed: x509: certificate has expired
    2. LOG-00273  0.1433  ERROR search-api TLS handshake failed: x509: certificate has expired o
    3. LOG-00002  0.1415  WARN auth-gateway JWT validation failed: token expired for user svc-ba
  hybrid (RRF)
    1. LOG-00002  0.0323 [bm25 #1, dense #3]  WARN auth-gateway JWT validation failed: token expired for user svc-ba
    2. LOG-00110  0.0308 [bm25 #6, dense #4]  WARN search-api JWT validation failed: token expired for user svc-mobi
    3. LOG-00084  0.0303 [bm25 #12, dense #1]  ERROR order-worker TLS handshake failed: x509: certificate has expired

=== [acronym] 'OOM'
  BM25
    1. LOG-00331  5.3652  ERROR order-worker kernel oom-killer terminated order-worker (out of m
  dense
    1. LOG-00331  0.2364  ERROR order-worker kernel oom-killer terminated order-worker (out of m
    2. LOG-00132  0.1323  ERROR checkout-api permission denied for relation inventory_items (rol
    3. LOG-00375  0.0904  ERROR billing-cron permission denied for relation invoices (role svc-m
  hybrid (RRF)
    1. LOG-00331  0.0328 [bm25 #1, dense #1]  ERROR order-worker kernel oom-killer terminated order-worker (out of m
    2. LOG-00132  0.0161 [bm25 #-, dense #2]  ERROR checkout-api permission denied for relation inventory_items (rol
    3. LOG-00375  0.0159 [bm25 #-, dense #3]  ERROR billing-cron permission denied for relation invoices (role svc-m

=== [paraphrase] 'out of memory'
  BM25
    1. LOG-00331  5.1776  ERROR order-worker kernel oom-killer terminated order-worker (out of m
    2. LOG-00001  3.7257  ERROR payments-svc upstream timed out (110: Connection timed out) whil
    3. LOG-00025  3.7257  ERROR checkout-api upstream timed out (110: Connection timed out) whil
  dense
    1. LOG-00331  0.2938  ERROR order-worker kernel oom-killer terminated order-worker (out of m
    2. LOG-00062  0.2539  ERROR payments-svc upstream timed out (110: Connection timed out) whil
    3. LOG-00221  0.2465  ERROR payments-svc upstream timed out (110: Connection timed out) whil
  hybrid (RRF)
    1. LOG-00331  0.0328 [bm25 #1, dense #1]  ERROR order-worker kernel oom-killer terminated order-worker (out of m
    2. LOG-00001  0.0318 [bm25 #2, dense #4]  ERROR payments-svc upstream timed out (110: Connection timed out) whil
    3. LOG-00062  0.0313 [bm25 #6, dense #2]  ERROR payments-svc upstream timed out (110: Connection timed out) whil

=== [negation] 'connection refused'
  BM25
    1. LOG-00265  5.1759  ERROR checkout-api database connection refused by db-primary; pool exh
    2. LOG-00199  5.0418  INFO checkout-api database connection pool healthy: zero refused conne
    3. LOG-00085  4.9453  ERROR checkout-api psycopg.OperationalError: connection to server at 1
  dense
    1. LOG-00266  0.3482  ERROR auth-gateway psycopg.OperationalError: connection to server at 1
    2. LOG-00183  0.3431  ERROR order-worker psycopg.OperationalError: connection to server at 1
    3. LOG-00225  0.3425  ERROR order-worker psycopg.OperationalError: connection to server at 1
  hybrid (RRF)
    1. LOG-00183  0.0311 [bm25 #7, dense #2]  ERROR order-worker psycopg.OperationalError: connection to server at 1
    2. LOG-00266  0.0309 [bm25 #9, dense #1]  ERROR auth-gateway psycopg.OperationalError: connection to server at 1
    3. LOG-00145  0.0308 [bm25 #6, dense #4]  ERROR payments-svc psycopg.OperationalError: connection to server at 1

=== [vendor-code] 'ORA-00942'
  BM25
    1. LOG-00091  9.4228  ERROR search-api ORA-00942: table or view does not exist (sessions) in
    2. LOG-00100  9.4228  ERROR billing-cron ORA-00942: table or view does not exist (sessions)
    3. LOG-00127  9.4228  ERROR billing-cron ORA-00942: table or view does not exist (orders) in
  dense
    1. LOG-00258  0.5772  ERROR auth-gateway ORA-00942: table or view does not exist (sessions)
    2. LOG-00100  0.5729  ERROR billing-cron ORA-00942: table or view does not exist (sessions)
    3. LOG-00290  0.5710  ERROR search-api ORA-00942: table or view does not exist (orders) in d
  hybrid (RRF)
    1. LOG-00100  0.0323 [bm25 #2, dense #2]  ERROR billing-cron ORA-00942: table or view does not exist (sessions)
    2. LOG-00258  0.0315 [bm25 #6, dense #1]  ERROR auth-gateway ORA-00942: table or view does not exist (sessions)
    3. LOG-00127  0.0315 [bm25 #3, dense #4]  ERROR billing-cron ORA-00942: table or view does not exist (orders) in
```

## Step 4: Interpret the Results Query by Query

**`exact-id` — `TXN-48213-QZ`.** BM25 scores the exact match at 17.8, almost twice the decoy `TXN-48213-QX` (9.3). The compound token `txn-48213-qz` occurs in exactly one document, so its IDF is maximal. Dense also ranks it first, but with only 0.486 against 0.313. The two IDs share most of their character n-grams, and the margin is thin. A neural embedder would do no better: to it, the two IDs *look* identical. Hybrid keeps the right answer at #1 with the maximum possible score, `2/61 = 0.0328`.

**`typo` — `certficate expired`.** This is where BM25 breaks. `certficate` is not in the vocabulary, so BM25 matches only `expired` and returns *JWT token expired* lines. Dense, thanks to character n-grams, finds the x509 certificate errors at #1 and #2. With k = 60, hybrid still favors the JWT lines, because they appear in *both* lists (dense ranked a JWT line #3). This is RRF's consensus bias at work, and Step 5 shows how `k` changes it.

**`acronym` — `OOM`.** BM25 finds only the one document that contains the standalone token `oom` (from `oom-killer`, split into parts). The 30 `OOMKilled` and `OutOfMemoryError` documents are invisible to it: `oomkilled` is a different token. Dense also ranks the anchor first, then drifts to unrelated `permission denied ... svc-mobile` lines, which happen to share the `<oo`/`om>`-style n-grams. Neither retriever knows that OOM, OOMKilled, exit code 137 and `OutOfMemoryError` are the same incident class. **Only a real semantic model, query expansion or a synonym table fixes this.** Hybrid can only merge what the retrievers found.

**`paraphrase` — `out of memory`.** Both retrievers find the anchor (it contains the literal words "out of memory"). Then both drift to `upstream timed out` lines, because `out` is a shared token. A neural model would rank the `OutOfMemoryError` lines highly here. The hashing embedder cannot, since there is no lexical overlap between "memory" and "OutOfMemoryError" beyond a few n-grams. *This is the honest limit of a dependency-free embedder.*

**`negation` — `connection refused`.** See Step 6.

**`vendor-code` — `ORA-00942`.** All 15 ORA-00942 lines tie in BM25 (same template, same length) at 9.42. Dense breaks the tie using the other tokens. Every result in all three lists is correct. When both retrievers agree on a whole set, RRF has nothing to fix.

## Step 5: Tune the RRF Constant k

Run the typo query again with a *top-heavy* fusion:

```bash
python labs/compare_search.py --query "certficate expired" -k 3 --rrf-k 1 --width 60
```

Expected output:

```text
indexed 400 docs with hashing embedder (dim=1024), rrf_k=1

=== [custom] 'certficate expired'
  BM25
    1. LOG-00002  3.0133  WARN auth-gateway JWT validation failed: token expired for u
    2. LOG-00003  3.0133  WARN checkout-api JWT validation failed: token expired for u
    3. LOG-00048  3.0133  WARN inventory-svc JWT validation failed: token expired for
  dense
    1. LOG-00084  0.1434  ERROR order-worker TLS handshake failed: x509: certificate h
    2. LOG-00273  0.1433  ERROR search-api TLS handshake failed: x509: certificate has
    3. LOG-00002  0.1415  WARN auth-gateway JWT validation failed: token expired for u
  hybrid (RRF)
    1. LOG-00002  0.7500 [bm25 #1, dense #3]  WARN auth-gateway JWT validation failed: token expired for u
    2. LOG-00084  0.5769 [bm25 #12, dense #1]  ERROR order-worker TLS handshake failed: x509: certificate h
    3. LOG-00003  0.4103 [bm25 #2, dense #12]  WARN checkout-api JWT validation failed: token expired for u
```

With `k = 1`, dense's #1 is worth `1/(1+1) = 0.5`, while BM25's #12 adds only `1/13 = 0.077`. The x509 certificate error jumps from #3 to #2 (0.5769), because a retriever's top pick now counts for much more than agreement deep in the list. The hand calculation for the winner: `1/(1+1) + 1/(1+3) = 0.5 + 0.25 = 0.75`, matching the output.

Rules of thumb:

| Traffic | Suggested k | Why |
|---|---|---|
| Mixed, unknown query types | 60 | Robust consensus; the published default |
| Many exact-ID / code lookups | 5–20 | Let a confident #1 win |
| Natural-language questions, strong dense model | 20–60 + `dense_weight` 1.5 | Lean on semantics without discarding BM25 |

Do not tune `k` on three queries. Build a labeled set of 50 or more `(query, relevant_ids)` pairs and pick the `k` that maximizes recall@10 or MRR. Lesson 4's assignment asks you to do exactly that.

## Step 6: Observe the Negation Blind Spot

```bash
python labs/compare_search.py --query "connection refused" -k 10 --width 60
```

Expected output:

```text
indexed 400 docs with hashing embedder (dim=1024), rrf_k=60

=== [custom] 'connection refused'
  BM25
    1. LOG-00265  5.1759  ERROR checkout-api database connection refused by db-primary
    2. LOG-00199  5.0418  INFO checkout-api database connection pool healthy: zero ref
    3. LOG-00085  4.9453  ERROR checkout-api psycopg.OperationalError: connection to s
    4. LOG-00103  4.9453  ERROR payments-svc psycopg.OperationalError: connection to s
    5. LOG-00113  4.9453  ERROR auth-gateway psycopg.OperationalError: connection to s
    6. LOG-00145  4.9453  ERROR payments-svc psycopg.OperationalError: connection to s
    7. LOG-00183  4.9453  ERROR order-worker psycopg.OperationalError: connection to s
    8. LOG-00225  4.9453  ERROR order-worker psycopg.OperationalError: connection to s
    9. LOG-00266  4.9453  ERROR auth-gateway psycopg.OperationalError: connection to s
    10. LOG-00321  4.9453  ERROR auth-gateway psycopg.OperationalError: connection to s
  dense
    1. LOG-00266  0.3482  ERROR auth-gateway psycopg.OperationalError: connection to s
    2. LOG-00183  0.3431  ERROR order-worker psycopg.OperationalError: connection to s
    3. LOG-00225  0.3425  ERROR order-worker psycopg.OperationalError: connection to s
    4. LOG-00145  0.3383  ERROR payments-svc psycopg.OperationalError: connection to s
    5. LOG-00370  0.3380  ERROR auth-gateway psycopg.OperationalError: connection to s
    6. LOG-00345  0.3366  ERROR payments-svc psycopg.OperationalError: connection to s
    7. LOG-00390  0.3337  ERROR order-worker psycopg.OperationalError: connection to s
    8. LOG-00030  0.3269  ERROR inventory-svc psycopg.OperationalError: connection to
    9. LOG-00275  0.3241  ERROR order-worker psycopg.OperationalError: connection to s
    10. LOG-00278  0.3181  ERROR auth-gateway psycopg.OperationalError: connection to s
  hybrid (RRF)
    1. LOG-00183  0.0311 [bm25 #7, dense #2]  ERROR order-worker psycopg.OperationalError: connection to s
    2. LOG-00266  0.0309 [bm25 #9, dense #1]  ERROR auth-gateway psycopg.OperationalError: connection to s
    3. LOG-00145  0.0308 [bm25 #6, dense #4]  ERROR payments-svc psycopg.OperationalError: connection to s
    4. LOG-00225  0.0306 [bm25 #8, dense #3]  ERROR order-worker psycopg.OperationalError: connection to s
    5. LOG-00199  0.0296 [bm25 #2, dense #14]  INFO checkout-api database connection pool healthy: zero ref
    6. LOG-00085  0.0296 [bm25 #3, dense #13]  ERROR checkout-api psycopg.OperationalError: connection to s
    7. LOG-00265  0.0294 [bm25 #1, dense #17]  ERROR checkout-api database connection refused by db-primary
    8. LOG-00113  0.0293 [bm25 #5, dense #12]  ERROR auth-gateway psycopg.OperationalError: connection to s
    9. LOG-00370  0.0291 [bm25 #13, dense #5]  ERROR auth-gateway psycopg.OperationalError: connection to s
    10. LOG-00345  0.0290 [bm25 #12, dense #6]  ERROR payments-svc psycopg.OperationalError: connection to s
```

LOG-00199 is an **INFO line saying everything is healthy** ("zero refused connections"). BM25 ranks it **#2**, because it contains `connection`, `refused` and even `database`. Dense ranks it #14, and hybrid still puts it at **#5**, above several real failures. Neither retriever understands that `zero` and `no` invert the meaning.

Notice also that the true anchor, LOG-00265 (`database connection refused by db-primary`), sits at BM25 #1 but dense #17, so hybrid demotes it to #7. RRF rewards agreement, and when one retriever is confidently right and the other is lukewarm, consensus can hurt.

Production fixes, cheapest first:

1. **Structured filters.** The query intent is "errors", so filter `level != INFO` *before* ranking. Logs have structure, so use it.
2. **Re-ranking.** A cross-encoder or an LLM judge over the top 20 (Module 4) reads query and document together and catches negation.
3. **Weighting.** `--rrf-k` and the `weights` argument change the trade-off, but they cannot add understanding that neither retriever has.

## Step 7: Measure Latency on 10,000 Documents

```bash
python labs/benchmark_latency.py
```

Expected output (timings vary by machine; the PASS verdict should not):

```text
corpus: 10000 docs | build: 2.4s (embedding + BM25)
queries: 400
latency ms  p50=2.23  p95=2.71  p99=3.61  mean=2.26
budget: p95 < 10 ms -> PASS
```

What is being timed: the full `engine.search(query, top_k=10)` call, including **query tokenization, query embedding, BM25 scatter-add, a 10,000 × 1,024 float32 mat-vec, two `argpartition` top-100 selections, vectorized RRF and construction of the Pydantic result objects**. The cost breaks down roughly as follows: the single-threaded `np.vecdot` mat-vec takes about 1.7 ms, BM25 for a few terms about 0.1 ms, and the rest is Python overhead. The run shown here was captured while other heavy jobs were running on the same 4-core machine. On an idle machine expect p50 around 1–2 ms. The p99 tail comes from the OS and other processes, not from the algorithm. That is why budgets are stated as p95 or p99 and measured over hundreds of queries after warm-up.

**Experiment.** Change `HashingEmbedder(dim=1024)` to `dim=4096` in the script. The mat-vec cost scales linearly with `d`, so p50 should increase noticeably while BM25 time stays flat.

## Debugging Notes

| Symptom | Likely cause | Fix |
|---|---|---|
| `dataset not found: labs/data/error_logs.jsonl` | Running from the wrong directory, or the file was deleted | `cd modules/m03_vector_search && python labs/generate_dataset.py` |
| `ModuleNotFoundError: m03_vector_search` | Running the script from a different working directory without `labs/_bootstrap.py` on the path | Always run `python labs/<script>.py` from the module root |
| `embedder unavailable: SentenceTransformerEmbedder requires 'sentence-transformers' ...` (exit 2) | Optional package not installed | `pip install sentence-transformers`. The first run downloads about 90 MB of model weights |
| `embedder unavailable: VOYAGE_API_KEY is not set` (exit 2) | Cloud embedder selected without a key | `export VOYAGE_API_KEY=...`, or use the default `--embedder hashing` |
| Rankings differ from this page | Changed seed, changed tokenizer, or edited `dataset.py` | `git diff`. `pytest tests/test_dataset.py` detects a drifted data file |
| Every dense score is ~0.0 | Query is only stopwords, or the embedder returned zero vectors | Expected behavior: the engine skips the dense list. Check `engine.dense_scores(q)`, which returns `None` |
| `benchmark_latency.py` says FAIL | Machine heavily overloaded, NumPy < 2.0, or someone replaced `matvec` with `@` (multi-threaded BLAS oversubscribes a busy CPU) | Check `np.__version__ >= 2`. Keep the single-threaded `matvec`. Re-run when the machine is idle |
| Hybrid results look identical to BM25 | `weights={"dense": 0}` was passed, or the dense list is empty | Print `hit.dense_rank`: `None` everywhere means dense contributed nothing |

## Optional: Swap in a Real Embedder

With `pip install sentence-transformers`, run:

```bash
python labs/compare_search.py --embedder sentence-transformers
```

Expect the `paraphrase` (`out of memory`) query to surface `java.lang.OutOfMemoryError` lines and the `acronym` query (`OOM`) to improve, while `exact-id` dense margins shrink further and `negation` stays broken. Write down which queries changed. That table is your evidence when you defend hybrid search in a design review. The output is not reproduced here because it depends on model weights and versions.
