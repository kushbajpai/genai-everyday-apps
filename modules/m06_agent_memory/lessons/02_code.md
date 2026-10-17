# Building a Thread-Safe SQLite Memory Manager with Background Compaction

This lesson walks through the production code in `src/m06_agent_memory/` block by block. Every snippet is copied from the real source; the prose explains *why* each block is shaped the way it is. You will cover the storage layer (`store.py`), the background condenser (`condenser.py`), the facade an agent loop calls (`manager.py`) and the Claude-backed summarizer (`llm.py`). Lesson 5 covers the vector index and the `AgentMemoryVault` built on top.

## Module Layout and Dependency Direction

```text
src/m06_agent_memory/
  models.py        Pydantic v2 models: ChatMessage, Summary, FactCandidate, Fact, ExecutionNode ...
  errors.py        AgentMemoryError -> StoreError, ConcurrentCompactionError, MemoryLLMError, ...
  tokens.py        TokenCounter Protocol + HeuristicTokenCounter (estimate, safe direction)
  embeddings.py    Embedder Protocol + HashingEmbedder (offline) + SentenceTransformerEmbedder (lazy)
  llm.py           Summarizer / FactExtractor Protocols + AnthropicMemoryLLM + RuleBasedMemoryLLM
  store.py         SQLiteMemoryStore: WAL, per-thread connections, transactions, fault hooks
  condenser.py     CompactionPolicy + MemoryCondenser (asyncio background task)
  manager.py       MemoryManager facade + to_anthropic_messages()
  vector_index.py  FactVectorIndex: copy-on-write numpy snapshots          (Lesson 5)
  vault.py         AgentMemoryVault: the assignment's reference solution   (Lesson 5)
```

Dependencies point one way: `vault -> manager -> condenser -> store -> models`. Nothing in `store.py` knows about LLMs, and nothing in `condenser.py` knows about SQL. Every external capability - token counting, embedding, summarization, extraction - sits behind a `typing.Protocol`, so tests inject deterministic fakes and production injects Claude without a single `if testing:` branch.

Naive vs production, at a glance:

| Concern | Naive | This module |
|---|---|---|
| Storage | `list` in RAM | SQLite, WAL, one connection per thread |
| Concurrency | hope | `RLock` + `BEGIN IMMEDIATE`, busy timeout |
| Failure | partial writes | one transaction per logical operation, fault-injection tests |
| Compaction | inline, when full | background task at 80%, single-flight, optimistic commit |
| Overflow | 400 error | emergency trim of the *view* |

## Data Models and Token Accounting

The models are the contract between layers. `ChatMessage` is frozen: once persisted, a message never changes, and making that a type-level guarantee prevents a whole class of "someone mutated the history" bugs.

```python
class ChatMessage(BaseModel):
    """One persisted conversation turn."""

    model_config = ConfigDict(frozen=True)

    id: int | None = None
    session_id: str
    role: Role
    content: str
    tokens: int = Field(ge=0)
    created_at: float = Field(default_factory=time.time)
```

`FactCandidate` is what an extractor proposes. It doubles as the JSON schema for Claude's structured outputs, so it uses only schema-friendly types. Validators canonicalize at the boundary - `"Allergic To"` becomes `allergic_to` - so the database never sees two spellings of one predicate.

```python
class FactCandidate(BaseModel):
    """A fact proposed by an extractor, before it is persisted.

    This is also the JSON schema handed to Claude's structured outputs, so it
    only contains plain, schema-friendly field types.
    """

    subject: str = Field(min_length=1, max_length=64, description="Entity the fact is about, usually 'user'.")
    predicate: str = Field(min_length=1, max_length=64, description="snake_case relation, e.g. name, prefers, allergic_to.")
    object: str = Field(min_length=1, max_length=256, description="The value, short and canonical.")
    cardinality: Cardinality = Field(description="'one' if a new value replaces the old one, 'many' if values accumulate.")
    confidence: float = Field(ge=0.0, le=1.0, default=0.9)

    @field_validator("subject", "predicate")
    @classmethod
    def _canonical(cls, value: str) -> str:
        canon = normalize_token(value)
        if not canon:
            raise ValueError("subject/predicate must contain at least one alphanumeric character")
        return canon

    @field_validator("object")
    @classmethod
    def _strip_object(cls, value: str) -> str:
        cleaned = _WS.sub(" ", value).strip().strip(".,;:!?").strip()
        if not cleaned:
            raise ValueError("object must not be empty")
        return cleaned
```

Token accounting uses an estimate. Claude's tokenizer is not public; the exact number comes from `POST /v1/messages/count_tokens`, which is a network round trip you do not want on every append. The heuristic deliberately *over*-estimates (about 4 characters per token plus a per-message framing overhead) because the failure modes are asymmetric: over-estimating compacts slightly early; under-estimating overflows the window.

```python
class HeuristicTokenCounter:
    """~4 characters per token, which over-estimates slightly for English prose.

    Over-estimating is the safe direction: compaction fires a little early
    instead of the request overflowing the window.
    """

    def __init__(self, chars_per_token: float = 4.0) -> None:
        if chars_per_token <= 0:
            raise ValueError("chars_per_token must be positive")
        self._cpt = chars_per_token

    def count(self, text: str) -> int:
        if not text:
            return 0
        return max(1, math.ceil(len(text) / self._cpt))


def message_tokens(counter: TokenCounter, content: str) -> int:
    """Tokens a single chat message occupies, including framing overhead."""
    return counter.count(content) + MESSAGE_OVERHEAD_TOKENS
```

If you need exactness (billing, hard limits near 1M tokens), keep the heuristic for the hot path and periodically reconcile with `count_tokens` - the 80% trigger gives you the margin to tolerate estimation error.

## Schema Design for Messages, Summaries and Facts

The schema encodes the memory taxonomy from Lesson 1 directly:

```python
_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    user_id    TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_sessions_user ON sessions(user_id, updated_at);

CREATE TABLE IF NOT EXISTS summaries (
    id                        INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id                TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    level                     INTEGER NOT NULL CHECK (level >= 0),
    content                   TEXT NOT NULL,
    tokens                    INTEGER NOT NULL CHECK (tokens >= 0),
    covers_through_message_id INTEGER NOT NULL,
    created_at                REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_summaries_session ON summaries(session_id, id);

CREATE TABLE IF NOT EXISTS messages (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    role        TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system', 'tool')),
    content     TEXT NOT NULL,
    tokens      INTEGER NOT NULL CHECK (tokens >= 0),
    created_at  REAL NOT NULL,
    archived_by INTEGER REFERENCES summaries(id) ON DELETE SET NULL
);
CREATE INDEX IF NOT EXISTS ix_messages_live ON messages(session_id, archived_by, id);

CREATE TABLE IF NOT EXISTS facts (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id           TEXT NOT NULL,
    subject           TEXT NOT NULL,
    predicate         TEXT NOT NULL,
    object            TEXT NOT NULL,
    object_norm       TEXT NOT NULL,
    cardinality       TEXT NOT NULL CHECK (cardinality IN ('one', 'many')),
    confidence        REAL NOT NULL CHECK (confidence BETWEEN 0 AND 1),
    source_session    TEXT,
    source_message_id INTEGER,
    embedder_id       TEXT,
    embedding         BLOB,
    created_at        REAL NOT NULL,
    updated_at        REAL NOT NULL,
    UNIQUE (user_id, subject, predicate, object_norm)
);
CREATE INDEX IF NOT EXISTS ix_facts_key ON facts(user_id, subject, predicate);

CREATE TABLE IF NOT EXISTS fact_history (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id        TEXT NOT NULL,
    subject        TEXT NOT NULL,
    predicate      TEXT NOT NULL,
    old_object     TEXT NOT NULL,
    new_object     TEXT NOT NULL,
    source_session TEXT,
    changed_at     REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS execution_nodes (
    session_id TEXT NOT NULL,
    node_id    TEXT NOT NULL,
    parent_id  TEXT,
    kind       TEXT NOT NULL,
    status     TEXT NOT NULL,
    payload    TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    PRIMARY KEY (session_id, node_id)
);
CREATE INDEX IF NOT EXISTS ix_nodes_parent ON execution_nodes(session_id, parent_id);
"""
```

Design decisions worth calling out:

* **`messages.archived_by`** references the summary that absorbed the message. `NULL` means "live in the buffer". The composite index `(session_id, archived_by, id)` makes "live messages of a session, in order" an index range scan. With `retention="delete"` compacted rows are physically removed instead; archive is the safer default because it keeps an audit trail and lets you rebuild summaries with a better model later.
* **`summaries.covers_through_message_id`** records exactly which prefix of the conversation a summary represents. Combined with monotonically increasing message ids, it makes compaction a range operation instead of a list of ids.
* **`facts` is keyed by `UNIQUE(user_id, subject, predicate, object_norm)`**, where `object_norm` is the lower-cased object. That single constraint gives you case-insensitive de-duplication for multi-valued predicates via `ON CONFLICT DO UPDATE`.
* **The embedding lives in the same row as the fact** (`embedding BLOB`, `embedder_id TEXT`). No dual write to a separate vector store, and `embedder_id` lets the index detect vectors produced by an older embedder and re-embed them.
* **`fact_history`** stores supersessions (`austin -> denver`), so you can explain and undo the agent's beliefs.
* **`execution_nodes`** stores agent trees as one row per node with a JSON payload - never a pickle.
* **`meta.schema_version`** lets old code refuse to open a newer database instead of corrupting it.

## Connections, WAL and Transactions

This is the heart of thread safety. The stdlib `sqlite3` driver is safe when each thread uses its own connection; sharing one connection across threads is where corruption-adjacent bugs and `ProgrammingError`s come from.

```python
    def _connect(self) -> sqlite3.Connection:
        if self._closed:
            raise StoreError("store is closed")
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is not None:
            return conn
        try:
            conn = sqlite3.connect(
                self._path,
                timeout=self._busy_timeout_ms / 1000,
                isolation_level=None,  # we issue BEGIN/COMMIT explicitly
                check_same_thread=False,  # only so close() can run from another thread
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")  # durable across app crashes in WAL mode
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute(f"PRAGMA busy_timeout={int(self._busy_timeout_ms)}")
        except sqlite3.Error as exc:
            raise StoreError(f"cannot open {self._path}: {exc}") from exc
        self._local.conn = conn
        self._local.in_txn = False
        with self._connections_lock:
            self._connections.append(conn)
        return conn

    def _fire(self, checkpoint: str) -> None:
        if self.fault_hook is not None:
            self.fault_hook(checkpoint)
```

* `threading.local()` gives each thread its own connection, created lazily on first use. `asyncio.to_thread` workers, request threads and background jobs all get theirs automatically.
* `isolation_level=None` turns off the driver's implicit transaction management. Implicit `BEGIN`s are the source of countless "why didn't this commit?" bugs; we issue `BEGIN`/`COMMIT` ourselves.
* `check_same_thread=False` is set *only* so `close()` can close every connection from the owning thread at shutdown; connections are still never used concurrently.
* `PRAGMA journal_mode=WAL`: readers do not block the writer and the writer does not block readers. Each reader sees a consistent snapshot. This is what lets `recall` and `build_context` run while a compaction commits.
* `synchronous=NORMAL` in WAL mode is durable across application crashes (only an OS crash or power loss can lose the last transactions) and much faster than `FULL`.
* `foreign_keys=ON` must be set per connection; SQLite defaults it to off.
* `busy_timeout` covers writers in *other processes*.
* `_fire()` is the fault-injection seam: named checkpoints inside transactions where tests can raise.

The transaction context manager is where atomicity is enforced:

```python
    @contextmanager
    def transaction(self, name: str) -> Iterator[sqlite3.Connection]:
        """Run a write transaction; any exception rolls back everything.

        ``name`` prefixes the fault-injection checkpoints and log lines.
        Nested transactions on the same thread are a programming error and
        are rejected instead of silently committing early.
        """
        conn = self._connect()
        if getattr(self._local, "in_txn", False):
            raise StoreError(f"nested transaction '{name}' on the same thread")
        with self._write_lock:
            try:
                conn.execute("BEGIN IMMEDIATE")
            except sqlite3.Error as exc:
                raise StoreError(f"{name}: cannot begin transaction: {exc}") from exc
            self._local.in_txn = True
            try:
                yield conn
                self._fire(f"{name}.before_commit")
                conn.execute("COMMIT")
            except BaseException as exc:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    logger.exception("%s: ROLLBACK failed", name)
                logger.warning("%s: transaction rolled back: %s", name, exc)
                if isinstance(exc, sqlite3.Error):
                    raise StoreError(f"{name}: {exc}") from exc
                raise
            finally:
                self._local.in_txn = False

    @contextmanager
    def snapshot(self) -> Iterator[sqlite3.Connection]:
        """A read transaction: all statements inside see the same WAL snapshot."""
        conn = self._connect()
        if getattr(self._local, "in_txn", False):
            yield conn  # already inside a write txn on this thread: reuse it
            return
        try:
            conn.execute("BEGIN DEFERRED")
            self._local.in_txn = True
            yield conn
        except sqlite3.Error as exc:
            raise StoreError(f"read failed: {exc}") from exc
        finally:
            self._local.in_txn = False
            if conn.in_transaction:
                conn.execute("COMMIT")
```

* **`BEGIN IMMEDIATE`** takes SQLite's write lock at the start rather than at the first write. With the default deferred mode, two transactions can both read, then both try to upgrade to a write lock, and one fails with `SQLITE_BUSY` mid-transaction - a classic deadlock-like error.
* **The in-process `RLock`** serializes writers inside this process. SQLite only allows one writer per file anyway; queuing on a Python lock is cheaper and fairer than spinning in the busy handler.
* **`except BaseException`** (not `Exception`) means even `asyncio.CancelledError` and `KeyboardInterrupt` roll back.
* **`sqlite3.Error` is wrapped** into `StoreError` so callers catch one domain exception; anything else (including an injected fault) is re-raised unchanged so tests can assert on it.
* **Nested transactions are rejected** loudly. The alternative - silently reusing the outer transaction or committing early - hides bugs.
* **`snapshot()`** opens a deferred read transaction so multi-statement reads (summary + messages) see one consistent state, even while another thread commits a compaction between the two `SELECT`s.

## Atomic Turns and Fact Upserts

A user turn produces a message and zero or more facts. They must land together:

```python
    def commit_turn(
        self,
        session_id: str,
        user_id: str,
        role: Role,
        content: str,
        tokens: int,
        candidates: Sequence[FactCandidate] = (),
        vectors: np.ndarray | None = None,
        embedder_id: str | None = None,
    ) -> TurnResult:
        """Persist a message and the facts extracted from it atomically."""
        with self.transaction("turn") as conn:
            self._ensure_session(conn, session_id, user_id)
            message = self._insert_message(conn, session_id, role, content, tokens)
            self._fire("turn.after_message")
            facts = self._upsert_facts(
                conn, user_id, session_id, message.id, candidates, vectors, embedder_id
            )
            self._fire("turn.after_facts")
            return TurnResult(message=message, facts=facts)
```

Note the two `_fire` checkpoints. The test suite raises at `turn.after_message`, `facts.after_upsert`, `turn.after_facts` and `turn.before_commit` and asserts the database *and* the in-memory index are byte-for-byte unchanged.

The upsert implements the cardinality rules from Lesson 1:

```python
    def _upsert_facts(
        self,
        conn: sqlite3.Connection,
        user_id: str,
        session_id: str | None,
        message_id: int | None,
        candidates: Sequence[FactCandidate],
        vectors: np.ndarray | None,
        embedder_id: str | None,
    ) -> FactWriteResult:
        if vectors is not None and len(vectors) != len(candidates):
            raise StoreError("vectors must align with candidates")
        result = FactWriteResult()
        now = time.time()
        for idx, cand in enumerate(candidates):
            vector = None if vectors is None else np.asarray(vectors[idx], dtype=np.float32)
            blob = None if vector is None else vector.tobytes()
            norm = cand.object.lower()
            if cand.cardinality is Cardinality.ONE:
                stale = conn.execute(
                    "SELECT id, object FROM facts WHERE user_id = ? AND subject = ? AND predicate = ? "
                    "AND object_norm != ?",
                    (user_id, cand.subject, cand.predicate, norm),
                ).fetchall()
                for row in stale:
                    conn.execute(
                        "INSERT INTO fact_history(user_id, subject, predicate, old_object, new_object, "
                        "source_session, changed_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (user_id, cand.subject, cand.predicate, row["object"], cand.object, session_id, now),
                    )
                    conn.execute("DELETE FROM facts WHERE id = ?", (row["id"],))
                    result.removed_ids.append(int(row["id"]))
            row = conn.execute(
                """
                INSERT INTO facts(user_id, subject, predicate, object, object_norm, cardinality, confidence,
                                  source_session, source_message_id, embedder_id, embedding,
                                  created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id, subject, predicate, object_norm) DO UPDATE SET
                    object = excluded.object,
                    confidence = MAX(facts.confidence, excluded.confidence),
                    source_session = excluded.source_session,
                    source_message_id = excluded.source_message_id,
                    embedder_id = COALESCE(excluded.embedder_id, facts.embedder_id),
                    embedding = COALESCE(excluded.embedding, facts.embedding),
                    updated_at = excluded.updated_at
                RETURNING *
                """,
                (
                    user_id, cand.subject, cand.predicate, cand.object, norm, cand.cardinality.value,
                    cand.confidence, session_id, message_id, embedder_id, blob, now, now,
                ),
            ).fetchone()
            result.written.append((_row_to_fact(row), vector))
            self._fire("facts.after_upsert")
        return result
```

* For **`one`** cardinality, any existing value for the same `(user, subject, predicate)` with a different normalized object is moved to `fact_history` and deleted, and its id is returned in `removed_ids` so the vector index can drop it.
* The insert uses **`ON CONFLICT ... DO UPDATE ... RETURNING *`** (SQLite 3.35+): one round trip to upsert and read back the canonical row, with `MAX(confidence)` so a low-confidence re-statement never downgrades a fact.
* **Vectors are passed in, not computed here.** The store is pure persistence; embedding is the caller's job and happens before the transaction opens, keeping the write lock short.
* The method returns `(Fact, vector)` pairs so the caller can update its cache *after* commit without re-reading or re-embedding.

## Optimistic Compaction Commits

Compaction is the one write whose inputs (a summary) are computed slowly, outside the transaction. That requires optimistic concurrency:

```python
    def commit_compaction(
        self,
        session_id: str,
        *,
        expected_summary_id: int | None,
        content: str,
        tokens: int,
        level: int,
        through_message_id: int,
        retention: Retention = "archive",
    ) -> Summary:
        """Atomically install a new summary and retire the messages it covers.

        Uses optimistic concurrency: if another worker installed a summary
        since we read ``expected_summary_id``, raise instead of clobbering it.
        """
        with self.transaction("compaction") as conn:
            current = conn.execute(
                "SELECT id FROM summaries WHERE session_id = ? ORDER BY id DESC LIMIT 1", (session_id,)
            ).fetchone()
            current_id = None if current is None else int(current["id"])
            if current_id != expected_summary_id:
                raise ConcurrentCompactionError(
                    f"session {session_id}: summary moved from {expected_summary_id} to {current_id}"
                )
            now = time.time()
            cur = conn.execute(
                "INSERT INTO summaries(session_id, level, content, tokens, covers_through_message_id, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (session_id, level, content, tokens, through_message_id, now),
            )
            summary_id = int(cur.lastrowid or 0)
            self._fire("compaction.after_summary")
            if retention == "delete":
                conn.execute(
                    "DELETE FROM messages WHERE session_id = ? AND id <= ? AND archived_by IS NULL",
                    (session_id, through_message_id),
                )
            else:
                conn.execute(
                    "UPDATE messages SET archived_by = ? WHERE session_id = ? AND id <= ? AND archived_by IS NULL",
                    (summary_id, session_id, through_message_id),
                )
            self._fire("compaction.after_prune")
```

(The method then returns the installed `Summary` model.)

* The caller passes the summary id it based its work on (`expected_summary_id`). If the active summary has changed - another process compacted first - the commit raises `ConcurrentCompactionError` and the work is discarded. Nothing is half-applied.
* Messages are retired by **id range** (`id <= through_message_id AND archived_by IS NULL`). Messages appended while the LLM was summarizing have larger ids and are untouched; this is what makes compaction safe to run concurrently with the conversation.
* Summary insert and message pruning happen in one transaction, with fault checkpoints between them. A crash between "summary written" and "messages archived" would otherwise double-count history.

## The Compaction Policy

All thresholds live in one validated model:

```python
class CompactionPolicy(BaseModel):
    """Thresholds that drive compaction. All ratios are fractions of the budget."""

    context_budget_tokens: int = Field(default=8_000, gt=0)
    trigger_ratio: float = Field(default=0.8, gt=0, le=1)
    target_ratio: float = Field(default=0.5, gt=0, lt=1)
    max_summary_ratio: float = Field(default=0.25, gt=0, lt=1)
    keep_recent_messages: int = Field(default=6, ge=1)
    retention: Retention = "archive"

    @model_validator(mode="after")
    def _check_ratios(self) -> CompactionPolicy:
        if self.target_ratio >= self.trigger_ratio:
            raise ValueError("target_ratio must be below trigger_ratio, or compaction would loop")
        if self.max_summary_ratio >= self.target_ratio:
            raise ValueError("max_summary_ratio must be below target_ratio")
        return self

    @property
    def trigger_tokens(self) -> int:
        return int(self.context_budget_tokens * self.trigger_ratio)

    @property
    def target_tokens(self) -> int:
        return int(self.context_budget_tokens * self.target_ratio)

    @property
    def max_summary_tokens(self) -> int:
        return int(self.context_budget_tokens * self.max_summary_ratio)
```

The validator enforces the hysteresis invariant `max_summary < target < trigger`. A misconfiguration such as `target >= trigger` would cause a compaction to leave usage above the trigger, so the next append would schedule another compaction, forever. That is a configuration bug you want to fail at startup, not discover in your LLM bill.

## The Background Condenser

Scheduling is synchronous and cheap; the work is asynchronous:

```python
    def maybe_schedule(self, session_id: str, current_tokens: int) -> asyncio.Task[CompactionReport | None] | None:
        """Start a background compaction if over threshold and none is running.

        Must be called from inside a running event loop. Returns the task (so
        callers *may* await it) or ``None`` when nothing was scheduled.
        """
        if not self.should_compact(current_tokens):
            return None
        if self.in_flight(session_id):
            logger.debug("compaction already in flight for %s", session_id)
            return None
        loop = asyncio.get_running_loop()
        task = loop.create_task(self._run_guarded(session_id), name=f"compact:{session_id}")
        self._tasks[session_id] = task
        logger.info(
            "scheduled compaction for %s at %d/%d tokens (%.0f%%)",
            session_id, current_tokens, self.policy.context_budget_tokens,
            100 * current_tokens / self.policy.context_budget_tokens,
        )
        return task

    async def _run_guarded(self, session_id: str) -> CompactionReport | None:
        """Background wrapper: a failed compaction must never crash the agent."""
        try:
            return await self.compact_now(session_id)
        except ConcurrentCompactionError as exc:
            logger.info("compaction skipped, lost optimistic race: %s", exc)
            return None
        except asyncio.CancelledError:
            logger.warning("compaction for %s cancelled", session_id)
            raise
        except Exception as exc:  # noqa: BLE001 - background task boundary
            self.failures += 1
            self.last_error = exc
            logger.error("compaction for %s failed (will retry on next trigger): %s", session_id, exc)
            return None

    async def drain(self) -> None:
        """Wait for every in-flight compaction (call on shutdown and in tests)."""
        pending = [t for t in self._tasks.values() if not t.done()]
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
```

* **Single-flight**: `_tasks[session_id]` holds the in-flight task; while it is not `done()`, further triggers are ignored.
* **`loop.create_task`** runs compaction concurrently with the conversation. `maybe_schedule` must be called from within a running loop, which the async `append`/`observe` methods guarantee.
* **`_run_guarded` is the task boundary.** An exception escaping a background task is logged as "Task exception was never retrieved" at best and lost at worst. The guard converts failures into a counter and `last_error`, logs them, and lets the *next* trigger retry. `CancelledError` is re-raised so shutdown works. The optimistic-lock miss is logged at info level: it is expected under multi-worker deployments, not an error.
* **`drain()`** is for graceful shutdown and for tests and labs that need deterministic output.

The compaction itself:

```python
    def _select_victims(self, messages: list[ChatMessage], summary_allowance: int) -> list[ChatMessage]:
        """Oldest-first selection that keeps the recent window when possible."""
        keep = self.policy.keep_recent_messages
        split = max(0, len(messages) - keep)
        victims, remaining = messages[:split], messages[split:]
        budget_for_live = self.policy.target_tokens - summary_allowance
        # Huge recent messages: eat into the recent window, but never the newest message.
        while len(remaining) > 1 and sum(m.tokens for m in remaining) > budget_for_live:
            victims.append(remaining.pop(0))
        return victims

    async def compact_now(self, session_id: str) -> CompactionReport | None:
        started = time.perf_counter()
        summary, messages = await asyncio.to_thread(self._store.context_snapshot, session_id)
        tokens_before = context_tokens(summary, messages)
        victims = self._select_victims(messages, self.policy.max_summary_tokens)
        if not victims:
            logger.debug("nothing to compact for %s", session_id)
            return None

        max_summary = self.policy.max_summary_tokens
        previous = summary.content if summary else None
        level = summary.level if summary else 0
        new_text = await self._summarizer.summarize(previous, victims, max_summary)
        new_tokens = self._counter.count(new_text)

        if new_tokens > max_summary:
            # Hierarchical step: summarize the summary into half the allowance.
            level += 1
            logger.info("summary for %s over budget (%d > %d); re-summarizing at level %d",
                        session_id, new_tokens, max_summary, level)
            new_text = await self._summarizer.summarize(new_text, [], max_summary // 2)
            new_tokens = self._counter.count(new_text)
            if new_tokens > max_summary:
                # Last resort: hard-truncate rather than blow the context window.
                new_text = new_text[: max_summary * 4]
                new_tokens = self._counter.count(new_text)
                logger.warning("summary for %s hard-truncated to %d tokens", session_id, new_tokens)

        if not new_text.strip():
            raise AgentMemoryError("summarizer returned empty text; refusing to drop history")

        through_id = victims[-1].id
        if through_id is None:
            raise AgentMemoryError("cannot compact unsaved messages")
        installed = await asyncio.to_thread(
            self._store.commit_compaction,
            session_id,
            expected_summary_id=summary.id if summary else None,
            content=new_text,
            tokens=new_tokens,
            level=level,
            through_message_id=through_id,
            retention=self.policy.retention,
        )
        remaining_tokens = sum(m.tokens for m in messages if m.id is not None and m.id > through_id)
        report = CompactionReport(
            session_id=session_id,
            compacted_messages=len(victims),
            tokens_before=tokens_before,
            tokens_after=installed.tokens + remaining_tokens,
            summary_id=installed.id or 0,
            summary_level=installed.level,
            summary_tokens=installed.tokens,
            duration_ms=(time.perf_counter() - started) * 1000,
        )
        self.reports.append(report)
        logger.info("compacted %s: %d msgs, %d -> %d tokens", session_id, report.compacted_messages,
                    report.tokens_before, report.tokens_after)
        if self._on_compacted is not None:
            self._on_compacted(report)
        return report
```

Walk through the decisions:

1. **Snapshot via `asyncio.to_thread`.** SQLite calls are blocking; running them in the default executor keeps the event loop responsive, and each executor thread gets its own connection thanks to `threading.local`.
2. **Victim selection** keeps the most recent `keep_recent_messages` verbatim (the model needs the immediate thread), and only eats into that window if the recent messages alone exceed the target - but never the newest message.
3. **The LLM call is outside any transaction.** It may take seconds; no lock is held.
4. **Hierarchical step**: if the new summary exceeds its allowance, summarize the summary into half the allowance and bump `level`. If even that fails, hard-truncate and log a warning - an over-budget summary must never be allowed to break the context window.
5. **Empty summaries are refused.** Dropping history in exchange for an empty string is data loss; raising lets `_run_guarded` record the failure and retry later.
6. **Commit with `expected_summary_id`** for optimistic concurrency, then emit a `CompactionReport` (useful for metrics: messages compacted, tokens before/after, duration).

## The MemoryManager Facade

The manager is what an agent loop calls:

```python
class MemoryManager:
    """Thread-safe, SQLite-backed short-term memory with async compaction."""

    def __init__(
        self,
        store: SQLiteMemoryStore,
        summarizer: Summarizer,
        *,
        counter: TokenCounter | None = None,
        policy: CompactionPolicy | None = None,
    ) -> None:
        self.store = store
        self.counter: TokenCounter = counter or HeuristicTokenCounter()
        self.policy = policy or CompactionPolicy()
        self.condenser = MemoryCondenser(store, summarizer, self.counter, self.policy)

    async def append(self, session_id: str, user_id: str, role: Role, content: str) -> AppendResult:
        if not content.strip():
            raise ValueError("refusing to store an empty message")
        tokens = message_tokens(self.counter, content)
        message = await asyncio.to_thread(self.store.append_message, session_id, user_id, role, content, tokens)
        return await self.after_write(session_id, message)

    async def after_write(self, session_id: str, message: ChatMessage) -> AppendResult:
        used = await self.context_tokens(session_id)
        task = self.condenser.maybe_schedule(session_id, used)
        return AppendResult(message=message, context_tokens=used, compaction_scheduled=task is not None)

    async def context_tokens(self, session_id: str) -> int:
        summary, messages = await asyncio.to_thread(self.store.context_snapshot, session_id)
        return context_tokens(summary, messages)

    async def build_context(self, session_id: str) -> ContextWindow:
        """Summary + live buffer, trimmed (in the view only) to the hard budget."""
        summary, messages = await asyncio.to_thread(self.store.context_snapshot, session_id)
        budget = self.policy.context_budget_tokens
        total = context_tokens(summary, messages)
        trimmed = 0
        view = list(messages)
        while total > budget and len(view) > 1:
            dropped = view.pop(0)
            total -= dropped.tokens
            trimmed += 1
        if trimmed:
            logger.warning(
                "emergency trim on %s: dropped %d messages from the view (compaction lagging)",
                session_id, trimmed,
            )
        return ContextWindow(
            summary=summary.content if summary else None,
            messages=view,
            tokens=total,
            budget=budget,
            emergency_trimmed=trimmed,
        )

    async def aclose(self) -> None:
        await self.condenser.drain()
```

* `append` computes the token estimate once, persists in a worker thread, then re-reads usage from the database. Reading usage from SQLite rather than keeping an in-process counter keeps it correct when several workers serve the same session.
* `after_write` is shared with the vault, which persists through its own atomic `commit_turn` but needs the same scheduling logic.
* `build_context` is where the hard budget is enforced. If compaction is lagging (slow model, outage) and usage exceeds 100%, the oldest messages are dropped **from the view only**, the database is untouched, and a warning is logged with the count. When compaction catches up, nothing was lost.

Turning a `ContextWindow` into a valid Claude request has its own rules:

```python
def to_anthropic_messages(window: ContextWindow, base_system: str) -> tuple[str, list[dict[str, Any]]]:
    """Render a ContextWindow as (system, messages) for ``client.messages.create``.

    * The rolling summary goes into the system prompt, not a fake user turn.
    * Claude requires the list to start with a ``user`` turn and roles to
      alternate; consecutive same-role turns are merged and a leading
      assistant turn (left behind by compaction) is folded into the summary.
    * The last message must not be an assistant turn - prefill is rejected
      on ``claude-opus-5-5`` - so a trailing assistant turn is moved to the
      system prompt as context.
    """
    system_parts = [base_system]
    if window.summary:
        system_parts.append(f"<conversation_summary>\n{window.summary}\n</conversation_summary>")
    rendered: list[dict[str, Any]] = []
    carried: list[str] = []
    for msg in window.messages:
        if msg.role == "system":
            system_parts.append(msg.content)
            continue
        role = "user" if msg.role in ("user", "tool") else "assistant"
        if not rendered and role == "assistant":
            carried.append(msg.content)
            continue
        if rendered and rendered[-1]["role"] == role:
            rendered[-1]["content"] += "\n\n" + msg.content
        else:
            rendered.append({"role": role, "content": msg.content})
    if rendered and rendered[-1]["role"] == "assistant":
        carried.append(rendered.pop()["content"])
    if carried:
        system_parts.append("<recent_assistant_context>\n" + "\n".join(carried) + "\n</recent_assistant_context>")
    if not rendered:
        raise ValueError("context has no user turn to send")
    return "\n\n".join(system_parts), rendered
```

* The rolling summary goes into the **system prompt**, not a fabricated user turn - the model should not believe the user said it.
* Claude's `messages` must start with a `user` turn and alternate; compaction can leave an assistant message first, so it is folded into the system context. Consecutive same-role turns are merged.
* A trailing assistant turn would be interpreted as **prefill**, which `claude-opus-5-5` rejects with a 400; it is moved to the system context as well.

## The Claude Summarizer and Extractor

Production summarization and extraction call `claude-opus-5-5` with structured outputs:

```python
    async def _parse(self, system: str, user: str, schema: type[Any]) -> Any:
        import anthropic

        try:
            response = await self._client.messages.parse(
                model=self._model,
                max_tokens=self._max_output_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_format=schema,
                output_config={"effort": self._effort},
            )
        except anthropic.RateLimitError as exc:
            raise MemoryLLMError(f"rate limited (retryable): {exc}") from exc
        except anthropic.APIStatusError as exc:
            raise MemoryLLMError(f"API error {exc.status_code}: {exc}") from exc
        except anthropic.APIConnectionError as exc:
            raise MemoryLLMError(f"connection error (retryable): {exc}") from exc

        if response.stop_reason == "refusal":
            raise MemoryLLMError("model refused the memory request")
        if response.stop_reason == "max_tokens":
            raise MemoryLLMError("structured output truncated at max_tokens")
        parsed = response.parsed_output
        if parsed is None:
            raise MemoryLLMError(f"no parsed output (stop_reason={response.stop_reason})")
        return parsed
```

* **`client.messages.parse(..., output_format=PydanticModel)`** returns a validated model in `response.parsed_output`; no hand-rolled JSON parsing or retries on malformed output.
* **No `temperature`**: sampling parameters are rejected on `claude-opus-5-5`. Consistency comes from the schema and the prompt.
* **`output_config={"effort": "low"}`**: memory upkeep is routine; low effort is cheaper and faster. Raise it if your extraction evals show misses.
* **Check `stop_reason` before trusting content**: `refusal` and `max_tokens` become `MemoryLLMError`, and so does a missing `parsed_output`.
* **Typed exception chain**: rate limits and connection errors are tagged retryable, other API status errors are not. The SDK already retries transient errors twice by default; the condenser's "retry on next trigger" policy handles longer outages.
* The `anthropic` import is lazy and the constructor refuses to start without `ANTHROPIC_API_KEY` unless a client is injected, so offline users and tests never touch the SDK.

The extraction prompt passes **known facts** so Claude reuses existing predicate names (`location`, not a new `lives_in`), and instructs it to mark cardinality explicitly - the store's conflict resolution depends on it.

For tests and offline labs, `RuleBasedMemoryLLM` implements the same two Protocols with regular expressions and an extractive summarizer. It is deliberately conservative (first-person declaratives only) and fully deterministic, which is exactly what you want from a test double - and it doubles as a degraded-mode fallback when the API is unavailable.
