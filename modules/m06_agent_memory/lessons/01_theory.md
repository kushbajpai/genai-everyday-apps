# Agent Memory: Taxonomies, Compaction and Durable State

In Module 5 you built a ReAct loop: think, act, observe, repeat. Every iteration appended to a growing `messages` list, and that list was the agent's only memory. That design has a short shelf life. A support agent talking to the same customer for six months, a coding agent grinding through a 4-hour refactor, a research agent that crashes halfway through and gets restarted on another machine: all of them need state that outlives the context window and the process.

This lesson covers the theory. Lesson 2 implements a production memory manager, Lesson 3 runs it through a 30-turn interview, and Lessons 4-5 build and benchmark the `AgentMemoryVault`.

## Why Agents Need Managed State

A model call is a pure function: `response = f(system, messages, tools)`. The model remembers nothing between calls. Everything an agent "knows" about the past has to be re-sent on every request. That has three consequences that senior engineers should treat as hard constraints, not tuning knobs.

**1. The window is finite and expensive.** `claude-opus-5-5` has a 1M-token context window and costs $4 per million input tokens. A 600K-token conversation costs $2.40 *per turn* in input alone, before output ($20/M). Prompt caching reduces the cost of a stable prefix, but a conversation that grows without bound eventually runs out of window, and well before that it gets slow and expensive. "We have 1M tokens, so we don't need memory management" is the 2026 version of "we have 64GB of RAM, so we don't need to free memory".

**2. Attention is not uniform.** Long contexts degrade gracefully, not perfectly. Facts stated once, 400 turns ago, compete with everything since. A user who said "I'm allergic to peanuts" in week one expects that to matter in week twelve. If that sentence is buried in 500K tokens of travel logistics, the model may weight it less than you want. Pulling durable facts out of the transcript and putting them in a short, structured block at the top of the prompt is both cheaper and more reliable.

**3. Processes die.** Pods get rescheduled, deploys roll, laptops close. If the only copy of the agent's state is a Python list in RAM, every crash is amnesia. Worse, if the agent was halfway through a side-effecting tool call ("reserve the hotel"), a naive restart may do it twice.

So "memory" for an agent is really three engineering problems:

| Problem | Question it answers | Technique |
|---|---|---|
| Context budgeting | What do we send on *this* call? | Buffers, summaries, compaction |
| Knowledge retention | What do we know about *this user/task* forever? | Entity extraction, vector recall |
| Execution durability | Where were we when we crashed? | State serialization, checkpoints |

The naive implementation solves none of them:

```python
# Naive: memory == a list in RAM
messages: list[dict] = []

def chat(user_text: str) -> str:
    messages.append({"role": "user", "content": user_text})
    reply = call_model(messages)            # grows forever, dies with the process
    messages.append({"role": "assistant", "content": reply})
    return reply
```

The production version you will build in this module looks more like this:

```python
# Production: memory is a service with durable state and a budget
async def chat(user_id: str, session_id: str, user_text: str) -> str:
    await vault.observe(user_id, session_id, "user", user_text)       # persist + extract facts atomically
    ctx = await vault.build_context(user_id, session_id, user_text)   # facts + summary + recent turns, within budget
    reply = await call_model(ctx)
    await vault.observe(user_id, session_id, "assistant", reply)      # may schedule background compaction
    return reply
```

The rest of this lesson explains every idea hiding behind those three calls.

## A Taxonomy of Agent Memory

The literature (and every framework) uses overlapping names. Here is a taxonomy that maps to concrete storage and lifetimes, which is what matters when you design a system.

### Short-term scratchpad

The agent's working memory *within one task*: the ReAct thought/action/observation trail, intermediate tool outputs, a plan being refined. Lifetime: one run. It is usually the bulk of the tokens, and most of it is worthless after the step that consumed it. A 20KB JSON tool result that answered "is the hotel available?" does not need to be re-sent 30 turns later; the conclusion ("available, 3 rooms") does.

Storage: in the message list, optionally checkpointed. Management: clear or summarize stale tool results.

### Conversation buffer

The raw recent turns, verbatim. The model needs these to follow the immediate thread ("make *that* one cheaper" refers to something said two turns ago). Common variants:

* **Full buffer** - everything. Simple, unbounded.
* **Window buffer** - last *N* messages. Bounded, but forgets abruptly: turn N+1 is simply gone.
* **Token-budgeted buffer** - as many recent messages as fit a token budget. Better, still forgets.

Storage: a `messages` table keyed by session. Lifetime: the session, but only a recent slice is "live" in the prompt.

### Summary memory

A compressed narrative of everything that fell out of the buffer. Instead of forgetting turn N+1, you fold it into a running summary. The summary is lossy by design - its job is to preserve the *gist* (decisions, open questions, commitments) at a fraction of the tokens.

Storage: a `summaries` table, one active row per session plus history. Lifetime: the session.

### Episodic memory

Records of *past experiences* as discrete episodes: "On 2026-09-12 the user booked a ryokan in Kyoto; the first choice was sold out; they were annoyed by the 7am checkout." Episodic memory lets an agent answer "what happened last time?" and learn from outcomes. It is typically stored as summarized sessions or task traces with timestamps and retrieved by similarity or recency.

Storage: archived summaries/traces with embeddings. Lifetime: long.

### Semantic entity memory

Distilled, de-duplicated *facts* about entities, independent of when they were said: `(user, allergic_to, peanuts)`, `(user, location, Denver)`, `(project_x, deadline, 2026-11-30)`. This is the most valuable long-term tier because it is compact, structured, queryable, and correctable. When the user says "I moved to Denver", the old location is *replaced*, not appended - something no summary or buffer does reliably.

Storage: a `facts` table of triples plus a vector index. Lifetime: until corrected or deleted (and it must be deletable - see pitfalls).

### Putting the tiers together

```text
                 lifetime -->
   one step      one session        many sessions          forever (until corrected)
 +------------+ +----------------+ +--------------------+ +--------------------------+
 | scratchpad | | buffer         | | episodic           | | semantic entities        |
 | tool I/O,  | | last N turns   | | past sessions,     | | (subject,predicate,obj)  |
 | thoughts   | | verbatim       | | outcomes, traces   | | name, prefs, constraints |
 +------------+ +----------------+ +--------------------+ +--------------------------+
       |               |  compaction        ^                       ^
       |               v                    | archive               | extraction
       |        +----------------+          |                       |
       +------->| summary memory |----------+-----------------------+
                | rolling gist   |
                +----------------+
   token cost:  high  ----------------------------------------------------->  low
   precision:   exact ----------------------------------------------------->  distilled
```

A useful rule: **data flows right, tokens flow left.** Raw material enters on the left and is progressively distilled; at prompt-assembly time you pull a small amount from each tier back into the window.

## Context Window Compaction Strategies

Compaction is the process of shrinking the live context while keeping what matters. There are three strategies worth knowing, and production systems combine them.

### Rolling summaries

Keep a single summary per session. When the buffer is too big, take the oldest messages, ask the LLM to fold them into the existing summary, store the new summary, and drop (or archive) those messages.

```text
 before:  [S0] m1 m2 m3 m4 m5 m6 m7 m8 m9 m10        (S0 = previous summary)
                \_______ victims _______/  \ keep /
 call:    S1 = summarize(previous=S0, new=[m1..m7])
 after:   [S1] m8 m9 m10
```

Properties:

* **O(1) prompt overhead**: one summary, bounded size.
* **Incremental cost**: each compaction only reads the previous summary plus the victims, not the whole history.
* **Drift**: every fold is lossy, and errors compound. A detail the summarizer dropped in fold #3 is gone forever. This is the main argument for *also* extracting entities (below) rather than trusting the summary to carry facts.

### Hierarchical summarization

A rolling summary grows too - each fold adds a little. Hierarchical summarization adds levels: when the level-0 summary exceeds its allowance, summarize *the summary* into a level-1 summary at half the size. Some systems keep explicit levels (chunk summaries, then section summaries, then a session summary), like a tree:

```text
 level 2:                       [ session gist ]
                               /                \
 level 1:          [ part A summary ]     [ part B summary ]
                   /       |       \        /        \
 level 0:      [c1 sum] [c2 sum] [c3 sum] [c4 sum] [c5 sum]
                 |        |        |        |        |
 raw:          m1..m20  m21..m40  ...      ...      m81..m100
```

The tree version is useful for *retrieval* ("zoom in to what happened in part A"), because you can keep the lower levels in storage and expand them on demand. The simpler version - re-summarize the rolling summary when it overflows - is what you will implement, and it already gives you a bounded summary size no matter how long the session runs.

### Entity extraction graphs

Instead of (or alongside) narrative summaries, extract structured facts from each turn and store them as a graph of `(subject, predicate, object)` triples:

```text
        (user) --name--> "Pri"
           |  \--location--> "Denver"        [superseded: "Austin"]
           |  \--allergic_to--> "peanuts"
           |  \--allergic_to--> "shellfish"
           |  \--prefers--> "trains over planes"
           \--works_at--> (Acme Fintech) --industry--> "fintech"
```

Triples have properties that summaries lack:

* **Addressable**: you can update exactly one fact (`location`) without rewriting anything else.
* **Conflict-aware**: a new value for a single-valued predicate supersedes the old one, with history.
* **Queryable**: "all allergies" is a filter, not a hope.
* **Cheap to inject**: 12 facts are ~100 tokens.

The cost is extraction quality: an LLM (or rules) must decide what is a durable fact, normalize predicates (`lives_in` vs `location` vs `city`), and avoid storing hypotheticals ("if I lived in Paris..."). You will use Claude with **structured outputs** so the extractor returns schema-valid JSON every time, and pass the already-known facts so it reuses existing predicate names.

### Comparing the strategies

| Strategy | Preserves | Loses | Cost per compaction | Best for |
|---|---|---|---|---|
| Window buffer (truncate) | recent turns exactly | everything older | zero | stateless chat, cheap bots |
| Rolling summary | gist, decisions | details, exact wording | 1 LLM call (small) | long single sessions |
| Hierarchical summary | gist at multiple zoom levels | fine detail at high levels | 1-2 LLM calls | very long sessions, retrieval |
| Entity extraction | durable facts, corrections | narrative, reasoning | 1 LLM call per user turn | cross-session personalization |

The production answer is "all of them, at different tiers": a token-budgeted buffer for the immediate thread, a rolling (hierarchically bounded) summary for the session narrative, and an entity store for anything that must survive sessions.

## Trigger, Target and Hysteresis: When to Compact

*When* you compact matters as much as *how*.

**Naive: compact when full.** If you wait until the next request would overflow, the user's turn blocks on an LLM summarization call (seconds), and you are one bad token estimate away from a 400 error. Token counts are estimates locally - Claude's tokenizer is not public, and the exact count only comes from `POST /v1/messages/count_tokens` - so "full" is fuzzy.

**Production: trigger early, compact to a target, in the background.**

```text
 tokens
 budget 100% |.............................................. hard ceiling (emergency trim)
 trigger 80% |-----------/|---------------/|----------------  schedule background compaction
             |          / |              / |
 target  50% |---------/--+-------------/--+---------------  compact down to here
             |        /   |            /   |
             |       /    |           /    |
             |      /     v          /     v
             +---------------------------------------------> turns
                    ^ trigger         ^ trigger
```

Three thresholds:

* **Trigger (80%)** - when usage crosses it, *schedule* a compaction as a background task. The current turn proceeds immediately; there is still 20% headroom for the next few turns while the summarizer runs.
* **Target (50%)** - compact enough that usage falls well below the trigger. The gap between trigger and target is **hysteresis**: without it, a compaction that only frees a few tokens would re-trigger on the very next message, and you would pay for a summarization call on every turn.
* **Hard ceiling (100%)** - if compaction is slow or failing and usage still exceeds the budget at prompt-assembly time, trim the oldest messages *from the view* (not from the database) so the request is valid. This is the circuit breaker; you should log it, alert on its frequency, and never rely on it.

Two more rules make background compaction safe:

1. **Single-flight per session.** At most one compaction task per session. If usage is still above the trigger while a compaction runs, do not start another one - it would summarize the same messages twice.
2. **Snapshot + optimistic commit.** The compaction reads a snapshot (summary id *S*, messages up to id *M*), calls the LLM *outside* any database transaction, and then commits "new summary + archive messages <= M" only if the active summary is still *S*. New messages written while the LLM was thinking have ids > M and are untouched. If another worker (another process, another pod) already compacted, the commit is rejected and the work is discarded. That is optimistic concurrency control, the same idea as an `ETag`/`If-Match` header.

## Entity Extraction Graphs and Conflict Resolution

Extraction is where long-term memory is won or lost, so it is worth being precise.

### What counts as a fact

A durable fact is something the user asserts about a stable state of the world: identity, location, role, preferences, constraints, possessions, relationships. Not facts: questions ("what's my budget?"), hypotheticals ("if I were vegan..."), transient states ("I'm tired"), and things the *assistant* said (unless your product wants to remember commitments - then extract them with a different subject).

### Normalization

`favourite city`, `Favorite_City`, and `favorite city` must be one predicate. Canonicalize subjects and predicates to `snake_case` at the boundary (the Pydantic model does this in a validator), and give the extractor the list of known facts so it reuses existing predicates instead of inventing synonyms.

### Cardinality decides conflict resolution

The single most important modelling decision is whether a `(subject, predicate)` key holds **one** value or **many**:

| Cardinality | Examples | New value means |
|---|---|---|
| one | name, location, budget, timezone, diet | **replace** the old value, record history |
| many | prefers, dislikes, allergic_to, speaks | **add** to the set (dedupe case-insensitively) |

Get this wrong and you get either amnesia ("I'm also allergic to shellfish" erasing "peanuts") or contradictions (`location = Austin` *and* `location = Denver`, with the model guessing which one is current). Store supersession history (`fact_history`) so you can audit why the agent believes what it believes, and so a mistaken correction can be undone.

### Atomicity with the source message

Write the message and the facts extracted from it **in the same database transaction**. If the process dies after storing the message but before storing the facts, a naive system would silently lose the fact forever (the message will never be re-extracted). If it dies after storing facts but before the message, you have facts with no provenance. One transaction, one commit, or nothing.

### Recall: only when relevant

Injecting every fact into every prompt works for 20 facts and fails for 2,000. Embed each fact, embed the current query, and inject the top-*k* facts whose cosine similarity exceeds a threshold. The threshold is the "when relevant" gate: for "stock market news today" nothing about the user's allergies should appear in the prompt. Tune it on labelled queries (the assignment's tests do exactly that).

## State Serialization Across Distributed Sessions

Conversation memory is only half of agent state. The other half is *execution state*: the plan, which sub-steps are done, which tool call is in flight, which sub-agent was spawned with what instructions. ReAct loops and multi-agent orchestrators produce a **tree**:

```text
 run-7  plan: "book a ryokan in Kyoto"                     [succeeded]
   |-- tool_call search_inns(...)  -> 12 hits              [succeeded]
   |-- subagent compare_prices                             [succeeded]
   |     |-- tool_call fetch(page1)                        [succeeded]
   |     \-- tool_call fetch(page2)                        [succeeded]
   \-- tool_call reserve(inn=..., idempotency_key=rsv-7-1) [running]   <-- worker dies here
```

If worker 1 dies while `reserve` is `running`, worker 2 must be able to (a) rebuild the tree, (b) find nodes that were `pending` or `running`, and (c) resume them *safely*.

### Store nodes, not blobs

The tempting design is to pickle the whole agent object into one BLOB. Don't:

* Pickles are tied to code versions (rename a class and old state fails to load) and are a remote-code-execution risk if the store is ever writable by anyone else.
* A single blob means every step rewrites the entire state - write amplification and lost-update races when two workers touch the same run.
* You cannot query "which runs have a node stuck in `running` for more than 10 minutes?".

Instead, store one row per node: `(session_id, node_id, parent_id, kind, status, payload_json, timestamps)`. Payloads are JSON validated by Pydantic on the way in and out. Each step is a small upsert. The tree is rebuilt by grouping on `parent_id`.

### Idempotency is the resume contract

Durable state tells worker 2 that `reserve` *might* have happened. It cannot tell it whether it did. The fix is an **idempotency key** stored in the node payload *before* the side effect is attempted, and passed to the external API. On resume, worker 2 retries with the same key; the external system deduplicates. Without that, "exactly-once" is a fantasy and resume means double-booking.

### Where the session lives

In a distributed deployment, any pod may serve the next turn of a session. That forces you to keep **zero authoritative session state in process memory**. Caches (like the vector index you will build) are fine as long as they can be rebuilt from the database and are bounded in staleness. SQLite is perfect for a single host and for this course; the same schema maps directly onto PostgreSQL (with `SELECT ... FOR UPDATE` or advisory locks replacing the in-process lock) when you outgrow one machine.

## Hybrid Memory Architecture: SQLite State + Vector Long-Term Storage

Here is the architecture you will implement. SQLite is the system of record for *everything*; a numpy index is a derived, rebuildable cache that makes recall fast.

```text
                               +-------------------------------+
   user turn ----------------->|        AgentMemoryVault       |
                               |  observe() / build_context()  |
                               +---+-----------+-----------+---+
                                   |           |           |
          (1) extract facts        |           |           | (5) recall(query)
     +-----------------------------+           |           +-------------------------+
     v                                         |                                     v
 +------------------------+                    |                     +-------------------------------+
 | FactExtractor          |                    |                     | FactVectorIndex (in RAM)      |
 | Claude structured out  |                    |                     | per-user numpy matrix (n x d) |
 | or rule-based fake     |                    |                     | copy-on-write snapshots       |
 +-----------+------------+                    |                     | cosine top-k, min_score gate  |
             | triples                         |                     +---------------^---------------+
             v                                 |                                     |
 +--------------------------------------------------------------+   (4) apply AFTER  |
 |                SQLite  (WAL, per-thread connections)          |       commit only  |
 |  (2) ONE transaction per turn:                                |--------------------+
 |      sessions | messages | facts(+embedding BLOB) | history   |   (cold start / TTL:
 |  summaries (rolling, level 0..n)                             |    rebuild from facts)
 |  execution_nodes (agent trees, JSON payloads)                 |
 +-----------------------------^--------------------------------+
                               | (3b) commit summary + archive msgs
                               |      (optimistic: expected_summary_id)
 +-----------------------------+--------------------------------+
 | MemoryCondenser  (asyncio background task, single-flight)    |
 |  (3a) usage >= 80% budget -> snapshot -> summarize (LLM,      |
 |        outside txn) -> re-summarize if over allowance         |
 +---------------------------------------------------------------+

 prompt assembly:  system = base + <user_facts>(top-k recalled) + <conversation_summary>
                   messages = live buffer (trimmed to 100% budget if compaction lags)
```

The numbered flow for one user turn:

1. **Extract** candidate facts from the message (LLM call, outside any transaction).
2. **Commit** the message and the facts, with their embeddings, in one SQLite transaction.
3. **Check usage**; at 80% schedule a background compaction (3a), which later commits the new summary and archives old messages atomically (3b).
4. **Publish** the committed facts to the in-memory index. A rolled-back transaction never reaches step 4, so recall can never return a fact that is not in the database.
5. **Recall** relevant facts for prompt assembly with a single matrix-vector product: well under a millisecond for thousands of facts.

Why SQLite and not "just a vector database"? Because most agent state is *relational and transactional* (sessions own messages, summaries cover message ranges, facts supersede facts, nodes have parents) and needs atomic multi-row updates. Vector search is one access path over one table. Putting the vectors next to the rows they describe, inside the same transactional store, removes an entire class of dual-write consistency bugs. When you have millions of facts per user, move the vectors to a dedicated ANN index - but keep SQLite (or Postgres) as the source of truth.

## Self-Managed Memory vs Claude's Server-Side Compaction and Memory Tool

You should know what the platform gives you before building your own.

**Server-side compaction (beta).** On current Claude models, including `claude-opus-5-5`, you can enable compaction with the `compact-2026-01-12` beta and `context_management={"edits": [{"type": "compact_20260112"}]}`. When the conversation approaches the trigger threshold (150K tokens by default), the API summarizes earlier context itself and returns a `compaction` block. Your client must append the full `response.content` (not just the text) to its message history so the compaction block replaces the summarized history on the next request.

**Context editing (beta).** A related feature (`context-management-2025-06-27`, e.g. `clear_tool_uses_20250919`) clears stale tool results or thinking blocks rather than summarizing - the managed version of "drop the scratchpad".

**Memory tool.** The memory tool (`{"type": "memory_20250818", "name": "memory"}`) lets Claude itself decide to save and read notes in a `/memories` directory across conversations. Importantly, it is *client-side*: Claude emits tool calls (view, create, edit, delete files) and **your application implements the storage**. The SDKs ship helpers for implementing the backend.

How that compares with what you build in this module:

| Concern | Server-side compaction | Memory tool | Self-managed (this module) |
|---|---|---|---|
| Who decides what to keep | the API | the model, via tool calls | your code + your extractor prompt |
| Where state lives | in the message history you resend | your storage, file-shaped | your database, schema you design |
| Structured, queryable facts | no | only if you parse the files | yes: triples, SQL, vectors |
| Cross-session recall | no (per conversation) | yes | yes |
| Atomicity with your app's data | n/a | your backend's job | one transaction with the message |
| Works with any model/provider | Claude only | Claude only | yes (summarizer/extractor behind a Protocol) |
| Effort to adopt | a beta flag | implement 6 file operations | this module |
| Auditability / GDPR delete | limited | file-level | row-level, `forget_user()` |

Pragmatic guidance:

* For a single long-running conversation where you only need the window not to overflow, **turn on server-side compaction** and stop there.
* When the *model* should decide what is worth remembering (open-ended assistants), the **memory tool** is a good fit - back it with a real store, not the local filesystem.
* When memory is a **product feature** - you need queryable user profiles, deterministic conflict resolution, compliance deletes, latency SLOs, provider independence, or memory shared across several agents - **own it**, as this module does. The techniques also combine: you can run self-managed entity memory *and* enable server-side compaction as the backstop for the raw window.

## Pitfalls and Failure Modes

**Summarizing inside the request path.** Blocking a user turn on a multi-second summarization call is the most common latency regression in agent products. Trigger early, compact in the background, keep an emergency trim.

**Summarizing inside a database transaction.** Holding a write lock while waiting on an LLM call blocks every other writer for seconds. Snapshot, release, call the LLM, then commit with an optimistic check.

**Trusting summaries to carry facts.** Rolling summaries drift. A fact dropped in fold #3 is gone. Extract durable facts separately into a structured store.

**No cardinality model.** Appending every value creates contradictions; replacing every value loses sets. Decide `one` vs `many` per predicate.

**Dual writes without atomicity.** Writing the message to SQLite and the facts to a separate vector DB in two steps guarantees divergence on the first crash between them. Commit together, publish to caches after commit.

**Unbounded caches across processes.** An in-memory index that never refreshes will serve stale facts after another pod writes a correction. Bound staleness with a TTL or invalidation messages.

**Sharing one SQLite connection across threads.** The stdlib driver is not designed for concurrent use of a single connection; use one connection per thread, WAL mode, a busy timeout, and an in-process write lock.

**Pickling agent state.** Version-fragile and unsafe. Serialize to JSON through validated models, one row per execution node.

**No idempotency keys.** Resume without idempotency means duplicate side effects.

**Forgetting to forget.** Long-term memory about people is personal data. You need a tested, row-level `forget_user()` path that also invalidates caches - not a TODO.

**Lexical embedders mistaken for semantic ones.** The offline hashing embedder used in tests matches words and character n-grams. It will happily match "favorite programming language" to `favorite_city = kyoto` because both contain "favorite". Measure retrieval accuracy on labelled queries, and switch to a semantic embedder when your queries paraphrase.
