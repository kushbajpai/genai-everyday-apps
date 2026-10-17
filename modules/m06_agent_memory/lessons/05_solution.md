# Benchmark Solution: AgentMemoryVault and Its Test Harness

This lesson walks through the reference implementation of the assignment - `src/m06_agent_memory/vault.py` and `vector_index.py`, built on the store and condenser from Lesson 2 - and the pytest harness that verifies every requirement offline. As before, all code is copied verbatim from the module source.

## Solution Architecture

The vault composes four parts, each mapped to requirements:

| Part | File | Requirements it satisfies |
|---|---|---|
| `SQLiteMemoryStore` | `store.py` | FR-1/2/3 persistence and conflict resolution, NF-1 thread safety, NF-3 transactions, FR-8 `forget_user` |
| `MemoryManager` + `MemoryCondenser` | `manager.py`, `condenser.py` | FR-5 rolling context, FR-6 background compaction, emergency trim |
| `FactVectorIndex` | `vector_index.py` | FR-4 recall, NF-2 sub-5 ms lookup, edge cases 3, 8, 9, 14 |
| `AgentMemoryVault` | `vault.py` | the public API; commit-then-publish ordering; extraction degradation |

The life of one `observe()` call:

```text
 observe(user, session, "user", text)
   |
   |-- (async) known = store.get_facts(user)               to_thread, read-only
   |-- (async) candidates = extractor.extract_facts(text)  LLM or rules; MemoryLLMError -> degrade
   |
   |-- to_thread(_commit_and_publish) ---------------------------------------------+
   |     vectors = embedder.embed(embedding_text(c) for c in candidates)           |
   |     with publish_lock:                                                        |
   |        store.commit_turn(message + facts, one txn)  --fail--> ROLLBACK, raise |
   |        index.apply(committed facts)                 only after COMMIT         |
   +-------------------------------------------------------------------------------+
   |
   |-- manager.after_write: usage = summary + live tokens; >= 80% -> schedule compaction task
   v
 ObserveResult(append, facts_written, facts_removed, extraction_error)
```

## Embedding Facts Offline: The Hashing Embedder

The vault needs vectors that are deterministic, dependency-free and fast enough that embedding a query costs microseconds, because query embedding is part of the 5 ms lookup budget. Feature hashing fits:

```python
    def features(self, text: str) -> list[tuple[str, float]]:
        words = [
            _stem(w) for w in _TOKEN_RE.findall(text.lower()) if len(w) > 1 and w not in STOPWORDS
        ]
        feats: list[tuple[str, float]] = []
        for word in words:
            feats.append((f"w:{word}", self._word_weight))
            padded = f"^{word}$"
            for i in range(len(padded) - 2):
                feats.append((f"c:{padded[i : i + 3]}", self._trigram_weight))
        return feats

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for feature, weight in self.features(text):
                idx, sign = _hash_feature(feature, self._dim)
                out[row, idx] += sign * weight
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        np.divide(out, norms, out=out, where=norms > 0)
        return out
```

* Each word (after stopword removal and light stemming, so `hates` meets `hate` and `allergies` meets `allergy`) contributes a word feature, and its character trigrams contribute smaller-weighted features that catch morphology the stemmer misses.
* Features are hashed with BLAKE2b into one of `dim` buckets, with a hash-derived **sign** so collisions cancel in expectation instead of accumulating bias.
* `_hash_feature` is `lru_cache`d, so repeated vocabulary costs a dictionary lookup.
* Rows are L2-normalized, so a dot product is cosine similarity. A stopword-only query produces the zero vector, which recall treats as "no match" (edge case 9).

A lexical embedder cannot know that "where does she live" relates to `location = denver`. The solution uses **document expansion**: each predicate is embedded together with the words people use when asking about it.

```python
PREDICATE_GLOSSES: dict[str, str] = {
    "name": "name called nickname who",
    "location": "lives live living city based home where",
    "occupation": "occupation job work role profession career",
    "prefers": "prefers likes enjoys preference",
    "dislikes": "dislikes hates avoid preference",
    "allergic_to": "allergy allergic food avoid health",
    "avoids_food": "food eat avoid diet",
    "diet": "diet food eat vegetarian vegan",
    "budget": "budget money cost spend price",
    "timezone": "timezone time zone schedule hours",
    "speaks": "speaks language languages",
    "must": "constraint requirement must limit",
}


def embedding_text(subject: str, predicate: str, obj: str) -> str:
    """Text actually embedded for a fact: canonical form plus predicate gloss."""
    gloss = PREDICATE_GLOSSES.get(predicate)
    if gloss is None and predicate.startswith("favorite_"):
        gloss = "favorite best preference"
    base = fact_text(subject, predicate, obj)
    return f"{base} ({gloss})" if gloss else base
```

On the labelled query set used by the tests, glosses raise top-1 accuracy from 7/12 to 11/12 (the threshold is 90%). It is also a liability: the gloss for `speaks` contains "language", which is why "favorite programming language" retrieves `speaks=hindi` in the lab. With a semantic embedder (`SentenceTransformerEmbedder`) you can drop the glosses. The `embedder_id` stored with every vector means switching embedders triggers re-embedding on load rather than silently mixing incompatible vector spaces.

## The Copy-On-Write Vector Index

The index is a per-user cache over the `facts` table: an immutable snapshot of `(ids, matrix, facts)` that readers use without locks.

```python
def cosine_scores(matrix: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Dot products of L2-normalized rows with a normalized query (= cosine)."""
    if matrix.shape[0] >= BLAS_MIN_ROWS:
        return matrix @ query
    return np.einsum("ij,j->i", matrix, query)


@dataclass(frozen=True, slots=True)
class _UserIndex:
    ids: np.ndarray  # (n,) int64
    matrix: np.ndarray  # (n, dim) float32, L2-normalized rows
    facts: tuple[Fact, ...]
    loaded_at: float
```

The `cosine_scores` helper is the result of a real benchmark failure during development. With `matrix @ q`, warm recall had a 10 microsecond median but a **4 ms p95 whenever the machine was busy**: numpy dispatches even a 1000x512 mat-vec to OpenBLAS, which wakes its worker threads; when the CPU is contended those threads wait for a scheduler tick (~4 ms on a 250 Hz kernel). `np.einsum` without `optimize` runs numpy's own single-threaded loop at ~0.1 ms with a flat tail. BLAS is still used above 50,000 rows, where its throughput wins. The lesson generalizes: measure latency under contention, and look at p95/p99, not the median.

Loading and refreshing snapshots:

```python
    def _load(self, user_id: str) -> _UserIndex:
        # Stamp with the *start* time: a load that began before a concurrent
        # commit must never win against the post-commit snapshot from apply().
        started = self._clock()
        rows = self._store.load_fact_rows(user_id)
        dim = self._embedder.dim
        eid = self._embedder.embedder_id
        matrix = np.zeros((len(rows), dim), dtype=np.float32)
        stale: list[int] = []
        for i, row in enumerate(rows):
            vec = None
            if row.embedder_id == eid and row.embedding is not None:
                candidate = np.frombuffer(row.embedding, dtype=np.float32)
                if candidate.shape == (dim,):
                    vec = candidate
            if vec is None:
                stale.append(i)
            else:
                matrix[i] = vec
        if stale:
            fresh = self._embedder.embed([rows[i].fact.embedding_text() for i in stale])
            for j, i in enumerate(stale):
                matrix[i] = fresh[j]
            self._store.update_embeddings([(rows[i].fact.id, eid, fresh[j]) for j, i in enumerate(stale)])
            logger.info("re-embedded %d facts for %s with %s", len(stale), user_id, eid)
        return _UserIndex(
            ids=np.fromiter((r.fact.id for r in rows), dtype=np.int64, count=len(rows)),
            matrix=matrix,
            facts=tuple(r.fact for r in rows),
            loaded_at=started,
        )

    def _snapshot(self, user_id: str) -> _UserIndex:
        with self._lock:
            snap = self._users.get(user_id)
        if snap is not None and self._clock() - snap.loaded_at < self._ttl:
            return snap
        fresh = self._load(user_id)  # outside the lock: DB I/O
        with self._lock:
            current = self._users.get(user_id)
            # Keep whichever is newer if a writer raced us.
            if current is None or current.loaded_at <= fresh.loaded_at:
                self._users[user_id] = fresh
                return fresh
            return current
```

* **DB I/O happens outside the lock**; the lock only guards the dictionary swap, so a slow cold load for one user never blocks recall for another.
* **Re-embedding on mismatch**: rows with a different `embedder_id`, a missing vector or the wrong dimension are re-embedded and written back in one transaction (edge case 14).
* **Snapshots are stamped with the load's start time**, and a fresh load only replaces the cached snapshot if it is not older. A reload that began before a concurrent commit therefore cannot overwrite the post-commit snapshot published by `apply()`.
* **TTL** bounds staleness when *another process* writes to the same database. Within one process, `apply()` keeps the cache exact.

Publishing committed writes:

```python
    def apply(self, user_id: str, result: FactWriteResult) -> None:
        """Merge a committed write into the user's snapshot (copy-on-write)."""
        if not result.written and not result.removed_ids:
            return
        with self._apply_lock:
            self._apply_locked(user_id, result)

    def _apply_locked(self, user_id: str, result: FactWriteResult) -> None:
        base = self._snapshot(user_id)
        drop = set(result.removed_ids) | {fact.id for fact, _ in result.written}
        keep_mask = np.array([fid not in drop for fid in base.ids.tolist()], dtype=bool)
        new_vectors: list[np.ndarray] = []
        need_embed: list[int] = []
        for i, (fact, vec) in enumerate(result.written):
            if vec is None or vec.shape != (self._embedder.dim,):
                need_embed.append(i)
                new_vectors.append(np.zeros(self._embedder.dim, dtype=np.float32))
            else:
                new_vectors.append(vec.astype(np.float32, copy=False))
        if need_embed:
            fresh = self._embedder.embed([result.written[i][0].embedding_text() for i in need_embed])
            for j, i in enumerate(need_embed):
                new_vectors[i] = fresh[j]
        added = np.vstack(new_vectors) if new_vectors else np.zeros((0, self._embedder.dim), np.float32)
        snap = _UserIndex(
            ids=np.concatenate([base.ids[keep_mask], np.array([f.id for f, _ in result.written], np.int64)]),
            matrix=np.vstack([base.matrix[keep_mask], added]),
            facts=tuple(f for f, k in zip(base.facts, keep_mask, strict=True) if k)
            + tuple(f for f, _ in result.written),
            loaded_at=max(base.loaded_at, self._clock()),
        )
        with self._lock:
            self._users[user_id] = snap
```

`apply` is read-modify-write, so concurrent appliers are serialized by `_apply_lock`; without it, two writers could each build a new snapshot from the same base and the second swap would drop the first writer's facts. Superseded ids are removed and upserted ids replaced, so re-stating a fact never duplicates it in the index. Rebuilding the arrays costs about a millisecond at 1,000 facts and only happens on writes.

The read path:

```python
    def search(
        self,
        user_id: str,
        query: str,
        *,
        k: int = 5,
        min_score: float = 0.0,
        predicates: Sequence[str] | None = None,
    ) -> list[ScoredFact]:
        snap = self._snapshot(user_id)
        if not snap.facts or k <= 0:
            return []
        q = self._embedder.embed([query])[0]
        if not q.any():
            return []  # query is all stopwords: nothing to match on
        scores = cosine_scores(snap.matrix, q)
        if predicates is not None:
            allowed = set(predicates)
            mask = np.fromiter((f.predicate in allowed for f in snap.facts), dtype=bool, count=len(snap.facts))
            scores = np.where(mask, scores, -np.inf)
        n = scores.shape[0]
        top = np.argpartition(-scores, k - 1)[:k] if n > k else np.arange(n)
        top = top[np.argsort(-scores[top], kind="stable")]
        return [
            ScoredFact(fact=snap.facts[i], score=float(scores[i]))
            for i in top.tolist()
            if scores[i] >= min_score
        ]
```

One embedding, one mat-vec, `argpartition` for top-k in O(n) instead of a full sort, then a stable sort of only the k winners. Predicate filters are applied as a mask (scores set to `-inf`) rather than by building a sub-matrix, which would allocate on every query. The `min_score` filter is the relevance gate.

## Commit-Then-Publish in the Vault

The vault's configuration surface:

```python
class VaultConfig(BaseModel):
    policy: CompactionPolicy = Field(default_factory=CompactionPolicy)
    recall_k: int = Field(default=5, ge=1, le=100)
    min_score: float = Field(default=0.3, ge=-1.0, le=1.0)
    extract_from_roles: tuple[Role, ...] = ("user",)
    index_ttl_seconds: float = Field(default=30.0, gt=0)
```

The most important method is the smallest one:

```python
    def _commit_and_publish(
        self,
        session_id: str,
        user_id: str,
        role: Role,
        content: str,
        candidates: Sequence[FactCandidate],
    ) -> TurnResult:
        vectors = (
            self.embedder.embed([embedding_text(c.subject, c.predicate, c.object) for c in candidates])
            if candidates
            else None
        )
        tokens = message_tokens(self.manager.counter, content)
        with self._publish_lock:
            result = self.store.commit_turn(
                session_id, user_id, role, content, tokens,
                candidates=candidates, vectors=vectors, embedder_id=self.embedder.embedder_id,
            )
            # Only reached if COMMIT succeeded: rolled-back facts never reach recall.
            self.index.apply(user_id, result.facts)
        return result
```

* **Embedding happens before the lock and the transaction**, keeping the critical section to the SQLite write plus an in-memory merge.
* **`index.apply` is only reached if `commit_turn` returned**, i.e. if `COMMIT` succeeded. An exception anywhere in the transaction - an injected fault, a constraint violation, a disk error - skips publication entirely (NF-3).
* **`_publish_lock` spans commit and publish**, so two in-process writers publish in the same order they committed. Without it, a writer that committed `location=austin` could publish *after* a writer that committed `location=denver`, leaving the stale value in the cache until TTL expiry.

`observe` orchestrates extraction, the atomic write and compaction scheduling:

```python
    async def observe(self, user_id: str, session_id: str, role: Role, content: str) -> ObserveResult:
        """Record one turn; extract and persist facts atomically with it.

        Raises whatever the transaction raised (``StoreError``, or an injected
        fault in tests) after rolling back - the turn is then *not* stored.
        Extraction failures are degraded, not fatal: the message is stored
        without facts and ``extraction_error`` says why.
        """
        if not content.strip():
            raise ValueError("refusing to store an empty message")
        candidates: list[FactCandidate] = []
        extraction_error: str | None = None
        if role in self.config.extract_from_roles:
            known = await asyncio.to_thread(self.store.get_facts, user_id)
            try:
                candidates = await self.extractor.extract_facts(content, known)
            except MemoryLLMError as exc:
                extraction_error = str(exc)
                logger.warning("fact extraction failed for %s; storing turn without facts: %s", user_id, exc)

        result = await asyncio.to_thread(self._commit_and_publish, session_id, user_id, role, content, candidates)
        append = await self.manager.after_write(session_id, result.message)
        return ObserveResult(
            append=append,
            facts_written=[f for f, _ in result.facts.written],
            facts_removed=list(result.facts.removed_ids),
            extraction_error=extraction_error,
        )
```

Extraction failures (`MemoryLLMError`) degrade to "store the message without facts" because losing the user's message is worse than missing a fact; the error is surfaced in the result for metrics and alerting. Storage failures, by contrast, propagate: the caller must know the turn was not recorded.

Recall and context assembly are thin wrappers:

```python
    def recall(
        self,
        user_id: str,
        query: str,
        *,
        k: int | None = None,
        min_score: float | None = None,
        predicates: Sequence[str] | None = None,
    ) -> list[ScoredFact]:
        """Vector lookup over the user's facts; sync and sub-millisecond when warm."""
        return self.index.search(
            user_id,
            query,
            k=k or self.config.recall_k,
            min_score=self.config.min_score if min_score is None else min_score,
            predicates=predicates,
        )
```

```python
    async def build_context(self, user_id: str, session_id: str, query: str) -> VaultContext:
        window = await self.manager.build_context(session_id)
        facts = self.recall(user_id, query)
        return VaultContext(facts=facts, window=window)
```

`recall` is deliberately synchronous: it touches only the in-memory snapshot on the warm path, so wrapping it in `to_thread` would add more latency (thread hop) than the lookup itself.

## The Test Harness Design

The harness has to prove concurrency, durability and latency properties offline and deterministically. Shared fixtures:

```python
@pytest.fixture(autouse=True)
def _no_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Guarantee the suite never reaches the network."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "memory.db"


@pytest.fixture
def store(db_path: Path):
    s = SQLiteMemoryStore(db_path)
    yield s
    s.close()


@pytest.fixture
def small_policy() -> CompactionPolicy:
    return CompactionPolicy(
        context_budget_tokens=400,
        trigger_ratio=0.8,
        target_ratio=0.5,
        max_summary_ratio=0.25,
        keep_recent_messages=4,
    )


@pytest.fixture
async def vault(db_path: Path, small_policy: CompactionPolicy):
    llm = RuleBasedMemoryLLM()
    v = AgentMemoryVault(db_path, summarizer=llm, extractor=llm, config=VaultConfig(policy=small_policy))
    yield v
    await v.aclose()
```

* **`_no_api_key` is autouse**: every test runs with `ANTHROPIC_API_KEY` removed, so any accidental construction of the real Claude client fails loudly instead of making a network call (NF-4).
* **Every test gets its own database file** under pytest's `tmp_path` - never `:memory:`, which the store rejects anyway.
* **The async `vault` fixture** relies on `asyncio_mode = auto` (set in the repository's `pytest.ini`) and closes the vault, draining background compactions, so no task leaks into the next test.
* **Test doubles implement the Protocols**, not mocks of internals: `RuleBasedMemoryLLM`, plus purpose-built summarizers in the condenser tests (`GatedSummarizer` blocks until released, `FailingSummarizer` raises, `VerboseSummarizer` ignores the budget), and a fake Anthropic client whose `messages.parse` returns scripted responses.

The suite has 62 tests across four files: `test_m06_store.py` (storage, concurrency, rollback, execution trees), `test_m06_condenser.py` (triggers, background behaviour, failure handling), `test_m06_llm_embeddings.py` (extractor rules, embedder properties, Claude adapter contract) and `test_m06_vault.py` (the assignment's acceptance tests).

## Testing Continuity, Compaction and Retrieval Accuracy

**Multi-session continuity** closes the first vault (dropping every cache and connection) and opens a second one on the same file, then queries a session that has never been written:

```python
async def test_multi_session_continuity(db_path: Path) -> None:
    first = make_vault(db_path)
    await seed_profile(first)
    await first.aclose()

    second = make_vault(db_path)  # new process, new session
    try:
        profile = second.profile("u1")
        assert profile["name"] == ["Priya Raman"]
        assert sorted(profile["allergic_to"]) == ["peanuts", "shellfish"]
        ctx = await second.build_context("u1", "s2", "any food allergies?")
        assert {sf.fact.object for sf in ctx.facts} >= {"peanuts", "shellfish"}
        assert ctx.window.messages == []  # new session starts with an empty buffer
        assert "<user_facts>" in ctx.render_memory_block()
    finally:
        await second.aclose()
```

**Compaction triggers** are tested at the manager level with exact arithmetic: the test appends fixed-size messages and asserts that scheduling happens on the first append that crosses 80%, never before, and that usage ends at or below the 50% target:

```python
async def test_trigger_fires_exactly_at_80_percent(db_path: Path, small_policy: CompactionPolicy) -> None:
    mgr = make_manager(db_path, RuleBasedMemoryLLM(), small_policy)
    try:
        trigger = small_policy.trigger_tokens  # 320 of 400
        text = "x" * 36  # 9 + 4 overhead = 13 tokens per message
        per = message_tokens(mgr.counter, text)
        scheduled_at: list[int] = []
        for _ in range(40):
            result = await mgr.append("s1", "u1", "user", text)
            if result.compaction_scheduled:
                scheduled_at.append(result.context_tokens)
                break
            assert result.context_tokens < trigger
        assert scheduled_at and trigger <= scheduled_at[0] < trigger + per
        await mgr.aclose()
        assert len(mgr.condenser.reports) == 1
        assert await mgr.context_tokens("s1") <= small_policy.target_tokens
    finally:
        mgr.store.close()
```

The background and single-flight behaviour uses a summarizer that blocks on an `asyncio.Event`, so the test can write messages *while compaction is in flight* and then assert that no second task was scheduled and that those late messages survived:

```python
async def test_compaction_runs_in_background_and_is_single_flight(db_path: Path, small_policy: CompactionPolicy) -> None:
    gate = GatedSummarizer()
    mgr = make_manager(db_path, gate, small_policy)
    try:
        filler = "y" * 120  # 34 tokens each
        while not (await mgr.append("s1", "u1", "user", filler)).compaction_scheduled:
            pass
        await asyncio.wait_for(gate.entered.wait(), timeout=2)
        # The agent keeps writing while the summarizer is blocked: no second task is scheduled.
        late = [await mgr.append("s1", "u1", "assistant", f"late reply {i}") for i in range(3)]
        assert not any(r.compaction_scheduled for r in late)
        assert mgr.condenser.in_flight("s1")
        gate.release.set()
        await mgr.aclose()
        assert gate.calls == 1
        live = mgr.store.live_messages("s1")
        # Messages written during the LLM call were not in the snapshot and must survive.
        assert [m.content for m in live[-3:]] == ["late reply 0", "late reply 1", "late reply 2"]
        assert mgr.store.latest_summary("s1") is not None
    finally:
        mgr.store.close()
```

**Entity retrieval accuracy** uses a labelled query set - paraphrased questions with the predicate that must rank first - and asserts top-1 accuracy of at least 90%, reporting the misses on failure so a regression is diagnosable from the CI log:

```python
LABELED_QUERIES = [
    ("what name should I call the user", "name"),
    ("where does the user live", "location"),
    ("what is the user's job", "occupation"),
    ("does she have any food allergies", "allergic_to"),
    ("what is the travel budget", "budget"),
    ("which languages does the user speak", "speaks"),
    ("what timezone for scheduling calls", "timezone"),
    ("is the user vegetarian or vegan diet", "diet"),
    ("favorite city to visit", "favorite_city"),
    ("constraints on the trip length", "must"),
    ("does the user prefer trains", "prefers"),
    ("what does the user hate", "dislikes"),
]
```

```python
async def test_entity_retrieval_accuracy(vault: AgentMemoryVault) -> None:
    await seed_profile(vault)
    correct = 0
    misses: list[str] = []
    for query, predicate in LABELED_QUERIES:
        hits = vault.recall("u1", query, k=1)
        if hits and hits[0].fact.predicate == predicate:
            correct += 1
        else:
            misses.append(f"{query!r} -> {hits[0].fact.predicate if hits else None}")
    accuracy = correct / len(LABELED_QUERIES)
    assert accuracy >= 0.9, f"top-1 accuracy {accuracy:.0%}; misses: {misses}"
```

The companion test `test_relevance_gate_returns_nothing_for_unrelated_queries` checks the other side of the threshold: unrelated and stopword-only queries must return nothing. Accuracy without a no-match test rewards a threshold of -1.

## Testing Concurrency, Rollback and Latency

**Concurrent writers** mixes both concurrency models the vault supports: eight asyncio conversations (whose SQLite work runs in executor threads) and four raw OS threads calling `remember` and `recall`, all against one vault. It then checks exact counts in SQLite *and* the index, and finally cold-reloads the index to confirm the cache agrees with the database:

```python
async def test_concurrent_writers_async_and_threads(db_path: Path) -> None:
    vault = make_vault(db_path, policy=CompactionPolicy(context_budget_tokens=100_000))
    try:
        users = [f"user{i}" for i in range(8)]

        async def converse(user: str) -> None:
            for j in range(15):
                await vault.observe(user, f"sess-{user}", "user", f"I like topic{j} for {user}.")

        errors: list[BaseException] = []

        def thread_writer(n: int) -> None:
            try:
                for j in range(25):
                    vault.remember("shared", [FactCandidate(subject="user", predicate="prefers",
                                                            object=f"t{n}-{j}", cardinality=Cardinality.MANY)])
                    vault.recall("shared", f"t{n}")
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=thread_writer, args=(n,)) for n in range(4)]
        for t in threads:
            t.start()
        await asyncio.gather(*(converse(u) for u in users))
        for t in threads:
            t.join()

        assert errors == []
        for user in users:
            assert len(vault.store.live_messages(f"sess-{user}")) == 15
            assert len(vault.facts(user)) == 15
            assert vault.index.size(user) == 15
        assert len(vault.facts("shared")) == 100
        vault.index.invalidate("shared")
        assert vault.index.size("shared") == 100  # cache and DB agree after a cold reload
    finally:
        await vault.aclose()
```

**Rollback on injected failure** arms the fault hook at four different checkpoints in turn - after the message insert, after a fact upsert, after all facts, and immediately before `COMMIT` - and asserts the full observable state (message counts, profile, index size) is identical after each failure. It then proves the vault is still healthy:

```python
async def test_rollback_on_injected_failure(db_path: Path) -> None:
    armed = {"checkpoint": None}

    def hook(checkpoint: str) -> None:
        if checkpoint == armed["checkpoint"]:
            raise InjectedFault(checkpoint)

    vault = make_vault(db_path, fault_hook=hook)
    try:
        await vault.observe("u1", "s1", "user", "My name is Ana and I live in Porto.")
        snapshot = (vault.store.message_counts("s1"), vault.profile("u1"), vault.index.size("u1"))
        for checkpoint in ["turn.after_message", "facts.after_upsert", "turn.after_facts", "turn.before_commit"]:
            armed["checkpoint"] = checkpoint
            with pytest.raises(InjectedFault):
                await vault.observe("u1", "s1", "user", "Actually I moved to Madrid and I'm allergic to cats.")
            armed["checkpoint"] = None
            assert (vault.store.message_counts("s1"), vault.profile("u1"), vault.index.size("u1")) == snapshot
        # The vault is still healthy after the failures.
        await vault.observe("u1", "s1", "user", "I moved to Madrid.")
        assert vault.profile("u1")["location"] == ["madrid"]
    finally:
        await vault.aclose()
```

**Lookup latency** seeds 1,000 facts, warms the index, and measures 400 queries per round:

```python
async def test_lookup_latency_under_5ms(vault: AgentMemoryVault) -> None:
    topics = ["hiking", "jazz", "python", "sushi", "tennis", "chess", "kyoto", "opera", "ramen", "yoga"]
    batch = [
        FactCandidate(subject="user", predicate=["prefers", "visited", "owns", "plays"][i % 4],
                      object=f"{topics[i % len(topics)]} item {i}", cardinality=Cardinality.MANY)
        for i in range(1000)
    ]
    vault.remember("bench", batch)
    vault.index.warm("bench")
    queries = ["what music does the user like", "favorite food", "sports played", "cities visited"]

    def p95_of_round() -> tuple[float, float]:
        samples = []
        for i in range(400):
            t = time.perf_counter()
            vault.recall("bench", queries[i % len(queries)], k=5, min_score=0.0)
            samples.append((time.perf_counter() - t) * 1000)
        samples.sort()
        return samples[int(0.95 * len(samples))], statistics.median(samples)

    # Best of 3 rounds: shared CI runners get descheduled for whole timer ticks
    # (~4ms), which says nothing about the code. A real regression (e.g. a DB
    # hit or a Python loop over facts per query) fails all three rounds.
    rounds = [p95_of_round() for _ in range(3)]
    best_p95, best_median = min(rounds)
    assert best_p95 < 5.0, f"best p95={best_p95:.3f}ms median={best_median:.3f}ms rounds={rounds}"
```

Best-of-three is a deliberate design choice for timing tests on shared CI runners: a genuine regression (a database hit per query, a Python loop over facts) fails all three rounds, while a single round disturbed by a noisy neighbour does not fail the build.

## Benchmark Results and Measured Latency

Run the full suite from the repository root:

```bash
python -m pytest modules/m06_agent_memory/tests
```

The repository's `pytest.ini` sets `-q`, so a green run prints one line of dots and a summary (`62 passed in ~3s` on the reference machine; timings vary).

Latency measured with `labs/lab_reliability.py` on the reference machine (4 vCPU container, Python 3.13, numpy 2.5, hashing embedder, `dim=512`):

| Facts per user | Cold load (SQLite -> numpy) | Warm recall p50 | Warm recall p95 | Warm recall p99 |
|---|---|---|---|---|
| 1,000 | ~16-18 ms | ~0.23-0.26 ms | ~0.36 ms | ~0.5 ms |
| 5,000 | ~100 ms | ~0.77 ms | ~0.99 ms | ~1.2 ms |

And the regression that motivated `cosine_scores`, measured on the same machine under CPU contention (2,000 calls, 1000x512 float32 matrix):

| Kernel | p50 | p95 |
|---|---|---|
| `matrix @ q` (OpenBLAS, multithreaded) | 0.011 ms | 4.0 ms |
| `np.einsum("ij,j->i", ...)` (single-threaded) | 0.13 ms | 0.23 ms |

Reading the numbers:

* Warm recall is dominated by Python overhead (query feature extraction, Pydantic `ScoredFact` construction) at 1,000 facts and by the mat-vec at 5,000. Both are linear in fact count; at ~20,000 facts per user you would approach the 5 ms budget and should move to an approximate nearest-neighbour index (HNSW via a dedicated library or `sqlite-vec`) while keeping SQLite as the source of truth.
* Cold load is the cost of the first recall for a user in a process (and after every TTL expiry). Warm the index at session start (`vault.index.warm(user_id)`) so the first user-facing recall is not the cold one.

## Known Limitations and Next Steps

**Lexical recall.** The hashing embedder plus glosses reaches 11/12 on the labelled set, but it does not understand paraphrase. Production deployments should use a semantic embedder and keep the labelled accuracy test, extended with real user queries.

**Rule-based extraction is a test double.** It misses paraphrases ("Denver is home now") and cannot detect retractions ("I'm not vegetarian anymore"). The Claude extractor handles both; a retraction needs an explicit delete operation in the schema the extractor can emit.

**Single-host locking.** The in-process `RLock` plus `BEGIN IMMEDIATE` is correct for one host. Across hosts, move to PostgreSQL: the schema carries over, `ON CONFLICT` and `RETURNING` work the same, the optimistic `expected_summary_id` check still prevents double compaction, and the vector cache's TTL (or `LISTEN/NOTIFY` invalidation) bounds staleness.

**Compaction granularity.** One rolling summary per session is simple and bounded. Long-lived assistants benefit from also archiving each session's final summary as an *episodic* memory with its own embedding, so the agent can recall "what happened last time" - a natural extension of the `summaries` table.

**When to use the platform instead.** If all you need is for a single long conversation not to overflow, Claude's server-side compaction (beta `compact-2026-01-12`) is less code. If the model should decide what to remember, the memory tool (`memory_20250818`) fits, backed by a store you implement. The self-managed vault earns its complexity when memory is a product feature: structured profiles, deterministic conflict resolution, compliance deletes, latency SLOs, and provider independence.
