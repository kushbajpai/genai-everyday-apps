# Capstone Assignment: Build the AgentMemoryVault

Your team runs a concierge agent that talks to the same customers for months. Product has three complaints: the agent forgets allergies and preferences after long conversations, it occasionally contradicts itself about where a customer lives, and p95 latency spikes whenever the conversation gets long. Your task is to build the memory component that fixes all three: an `AgentMemoryVault`.

## Problem Statement

Build `AgentMemoryVault`, a thread-safe hybrid memory service that:

1. **Maintains rolling conversational context** per session: a verbatim recent buffer plus a rolling summary, compacted in the background when usage reaches 80% of a token budget.
2. **Automatically extracts key facts** about the user from each user turn as `(subject, predicate, object)` entity triples and persists them in SQLite, resolving conflicts (a new city replaces the old one; a new allergy is added to the existing ones).
3. **Recalls relevant historical facts via vector search** when - and only when - they are relevant to the current query, fast enough to sit in the request path.

The vault must survive process restarts (a new process sees everything a previous one committed), concurrent writers, and failures in the middle of a write.

You may reuse `SQLiteMemoryStore`, `MemoryCondenser` and `MemoryManager` from Lesson 2, or write your own. The LLM-dependent parts (summarizer, fact extractor) must sit behind Protocols, with a deterministic offline implementation for tests and a Claude (`claude-opus-5-5`, structured outputs) implementation for production.

## Functional Requirements

**FR-1 Observe.** `async observe(user_id, session_id, role, content) -> ObserveResult` records one turn. For roles configured for extraction (default: `user`), it extracts fact candidates and persists the message **and** its facts in a single transaction. The result reports the stored message, facts written, ids of superseded facts, whether compaction was scheduled, and any extraction error.

**FR-2 Fact model.** Facts are triples scoped to a user, with canonical `snake_case` subjects and predicates, a cardinality (`one` or `many`), a confidence in `[0, 1]`, provenance (session and message id) and timestamps.

**FR-3 Conflict resolution.**
* `one`: a new object for the same `(user, subject, predicate)` replaces the old one; the old value is recorded in a history table.
* `many`: values accumulate; re-stating an existing value (case-insensitively) updates it rather than duplicating it.

**FR-4 Recall.** `recall(user_id, query, k=None, min_score=None, predicates=None) -> list[ScoredFact]` returns at most `k` facts ordered by cosine similarity, excluding anything below `min_score` (the relevance gate), optionally filtered by predicate. It must be a synchronous call that does not touch the database on the warm path.

**FR-5 Rolling context.** `async build_context(user_id, session_id, query) -> VaultContext` returns the recalled facts plus a `ContextWindow` (summary, live messages, token count) that never exceeds the configured budget, and can render a memory block for the system prompt.

**FR-6 Compaction.** When summary tokens + live message tokens reach `trigger_ratio` (0.8) of the budget, schedule exactly one background compaction for that session that brings usage below `target_ratio` (0.5) while keeping the most recent `keep_recent_messages` verbatim. Compaction failures must not crash the agent or lose messages.

**FR-7 Multi-session continuity.** A vault opened on the same database file in a new process (fresh object, cold caches) must return the same profile and recall results for a user, in a new session.

**FR-8 Administration.** `facts(user_id)`, `profile(user_id)` (facts grouped by predicate), `remember(user_id, candidates)` for explicit writes, `forget_user(user_id)` that erases all of a user's rows and cached vectors, and `aclose()` that drains background work and closes connections.

## Non-Functional Constraints

| ID | Constraint | How it will be verified |
|---|---|---|
| NF-1 | **Thread-safe**: concurrent `observe`/`remember`/`recall` from asyncio tasks and OS threads, with no lost writes and no `database is locked` errors | 8 async conversations + 4 writer threads against one vault; exact row and index counts |
| NF-2 | **Sub-5 ms lookup**: warm `recall` p95 < 5 ms with 1,000 facts for one user | timed test, 400 queries, best of 3 rounds |
| NF-3 | **Transactional**: any failure inside a write rolls back *all* rows of that write; caches never expose rolled-back data | fault hook raises at named checkpoints; DB and index compared before/after |
| NF-4 | **Offline testable**: full test suite passes with no network and no API key | CI runs with `ANTHROPIC_API_KEY` unset |
| NF-5 | Python 3.13, type hints throughout, Pydantic v2 models, `logging` (no `print` in library code), no placeholders | review |
| NF-6 | stdlib `sqlite3` (WAL), `numpy` for vectors; no external database or vector service | review |
| NF-7 | Claude usage follows current API rules: `claude-opus-5-5`, no `temperature`, structured outputs, `stop_reason` checked | review + fake-client tests |

## Interface Contract

Your implementation must expose at least this surface (names may be imported from your package root):

```python
class VaultConfig(BaseModel):
    policy: CompactionPolicy          # budget, trigger_ratio=0.8, target_ratio=0.5, keep_recent_messages, retention
    recall_k: int = 5
    min_score: float = 0.3            # relevance gate, tune on labelled queries
    extract_from_roles: tuple[Role, ...] = ("user",)
    index_ttl_seconds: float = 30.0   # bound on cross-process staleness of the in-memory index


class AgentMemoryVault:
    def __init__(self, db_path: str | Path, *, summarizer: Summarizer | None = None,
                 extractor: FactExtractor | None = None, embedder: Embedder | None = None,
                 counter: TokenCounter | None = None, config: VaultConfig | None = None,
                 fault_hook: Callable[[str], None] | None = None) -> None: ...

    async def observe(self, user_id: str, session_id: str, role: Role, content: str) -> ObserveResult: ...
    def recall(self, user_id: str, query: str, *, k: int | None = None, min_score: float | None = None,
               predicates: Sequence[str] | None = None) -> list[ScoredFact]: ...
    async def build_context(self, user_id: str, session_id: str, query: str) -> VaultContext: ...
    def remember(self, user_id: str, candidates: Sequence[FactCandidate]) -> list[Fact]: ...
    def facts(self, user_id: str) -> list[Fact]: ...
    def profile(self, user_id: str) -> dict[str, list[str]]: ...
    def forget_user(self, user_id: str) -> int: ...
    async def aclose(self) -> None: ...
```

The `fault_hook` is called with a checkpoint name at points inside your transactions (at minimum: after the message insert, after each fact upsert, and before commit). Tests install a hook that raises there.

## Edge Cases You Must Handle

1. **Empty or whitespace-only messages** - reject with `ValueError`; never store them.
2. **Questions and hypotheticals** - "What is my name?" must not create a fact.
3. **Corrections** - "Actually I moved to Denver" supersedes `location=austin`; recall must return only `denver` immediately afterwards (no stale cache).
4. **Accumulation** - "I'm allergic to shellfish as well" must not remove `peanuts`.
5. **Case-insensitive duplicates** - "Trains" and "trains" are one `prefers` fact.
6. **Extractor failure** (rate limit, refusal, malformed output) - store the message without facts, report `extraction_error`, do not raise.
7. **Failure mid-transaction** - nothing from that turn is visible afterwards, in SQLite or in recall.
8. **Unrelated queries** - "stock market news today" returns no facts.
9. **Stopword-only queries** ("the", "what is it") - return `[]`, do not divide by zero.
10. **Cross-user isolation** - Alice's facts never appear in Bob's recall; a session id cannot be reused by another user.
11. **Compaction lagging or failing** - `build_context` must still return a window within budget (trim the *view*, not the database).
12. **Messages arriving during compaction** - must not be summarized or deleted by the in-flight compaction.
13. **Two compactions racing** (two processes) - at most one wins; the loser must not corrupt state.
14. **Embedder change** - opening a database whose vectors came from a different embedder (or dimension) must not crash recall; vectors are recomputed.
15. **`:memory:` database paths** - reject them (each per-thread connection would see a different database).

## Deliverables and Submission

1. Your package under `src/` with `AgentMemoryVault` and its dependencies.
2. A pytest suite under `tests/` that runs offline (`pytest modules/m06_agent_memory/tests`) and covers, at minimum: multi-session continuity, compaction triggers, entity retrieval accuracy (top-1 >= 90% on a labelled query set), concurrent writers, rollback on injected failure, and lookup latency.
3. A short `DESIGN.md` section in your PR description (not a file) explaining: your cardinality model, how you keep the vector cache consistent with SQLite, your relevance threshold and how you chose it, and when you would switch to Claude's server-side compaction or memory tool instead.

Hints:

* Do the LLM extraction and the embedding **before** opening the write transaction; keep transactions short.
* Update the in-memory index only **after** the commit succeeds, and serialize "commit then publish" so two in-process writers publish in commit order.
* Profile your recall path under CPU contention, not just on an idle laptop. A tiny BLAS call can have a very different p95 than p50.

## Grading Rubric

| Criterion | Pass | Good | Production-Ready |
|---|---|---|---|
| **Persistence & schema** | Messages and facts stored in SQLite; survives restart | Normalized schema with sessions, summaries, facts, history; indexes on hot paths | Schema versioning; embeddings stored with embedder id; row-level `forget_user`; execution-tree table for agent state |
| **Thread safety** | No crashes with sequential use from two threads | Per-thread connections, WAL, busy timeout; concurrent-writer test passes | Write lock + `BEGIN IMMEDIATE`; nested-transaction guard; commit-then-publish ordering; async paths use `to_thread` |
| **Transactions & rollback** | Writes wrapped in a transaction | Message + facts committed atomically; rollback test at one checkpoint | Fault hooks at multiple checkpoints; DB **and** cache verified unchanged; compaction commit also atomic and optimistic |
| **Fact extraction** | Extracts names and a few preferences | Pydantic-validated triples; cardinality-based conflict resolution with history | Claude structured outputs with `stop_reason` handling, known-facts prompting, graceful degradation on extractor failure |
| **Recall** | Returns facts by keyword match | Vector search with top-k and a threshold; >= 90% top-1 on labelled queries | Copy-on-write in-memory index, TTL-bounded staleness, embedder migration, predicate filters, no-match gate tested |
| **Latency** | Recall works on 1,000 facts | p95 < 5 ms measured in a test | p95 < 1 ms warm; cold-load measured separately; tail latency robust under CPU contention |
| **Compaction** | Old messages truncated when over budget | Rolling summary at 80% trigger, 50% target, recent window kept | Background single-flight task, optimistic commit, hierarchical re-summarization, emergency trim, failures counted and retried |
| **Testing** | Happy-path tests pass offline | All required scenarios covered, deterministic | Edge cases above covered; concurrency and latency tests stable across repeated runs; no network access possible |
| **Code quality** | Runs, readable | Type hints, Pydantic v2, logging, Protocols for LLM/embedder | Clear module boundaries, domain exception hierarchy, docstrings explaining invariants, zero TODOs |
