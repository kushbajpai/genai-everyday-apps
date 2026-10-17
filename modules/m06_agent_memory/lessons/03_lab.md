# Lab: A 30-Turn Interview with Aggressive Compaction

In this lab you drive the memory stack through a realistic conversation: a travel assistant interviews a user over 30 turns. The context budget is deliberately tiny (600 tokens) so you can watch the condenser fire, the raw buffer get physically deleted, and the user's name, preferences and constraints survive anyway - including into a brand-new session in a new process. A second script measures recall latency, proves transactional rollback, and resumes a crashed agent's execution tree.

Everything runs offline with the deterministic `RuleBasedMemoryLLM`. With `ANTHROPIC_API_KEY` set, `--live` swaps in Claude (`claude-opus-5-5`) for extraction and summarization.

## Lab Goals and Setup

By the end of the lab you will have:

1. Watched compaction trigger at exactly 80% of the budget and compact down below the 50% target.
2. Verified that 48 of 60 raw messages were deleted from SQLite while every user fact survived.
3. Seen single-valued facts superseded (`austin -> denver`, `Priya Raman -> Pri`) with history.
4. Recalled facts by vector search from a fresh process, with a relevance gate that returns nothing for unrelated queries.
5. Measured warm recall latency against the 5 ms budget.
6. Injected a crash mid-transaction and confirmed no partial state leaked into SQLite or the index.
7. Resumed an in-flight tool call from a persisted execution tree.

Setup (from the module directory):

```bash
cd modules/m06_agent_memory
python -m pip install -r requirements.txt     # numpy, pydantic, anthropic - already in the course env
python labs/lab_interview.py --help
```

No API key is needed. The scripts add `src/` to `sys.path` themselves, so you do not need to install the package.

## Step 1: Inspect the Inputs and the Budget

The interview is a list of `(user turn, scripted assistant reply)` pairs. A few of the 30 turns:

```python
INTERVIEW: list[tuple[str, str]] = [
    ("Hi there, my name is Priya Raman.", "Nice to meet you, Priya! What brings you here today?"),
    ("I want help planning a two week trip next spring.", "Great - let's build a profile first. Where are you based?"),
    ("I live in Austin, Texas.", "Got it. What do you do for work?"),
```

Later turns include a correction (`"Actually, I moved to Denver last month."`), a nickname (`"Please call me Pri, everyone does."`), an additional allergy (`"I'm allergic to shellfish as well."`), questions that must *not* become facts (`"How long is the flight from Denver to Tokyo?"`), and plenty of logistics chatter that only matters within the session.

The vault is configured with an aggressive policy:

```python
def build_vault(db_path: Path, live: bool) -> AgentMemoryVault:
    policy = CompactionPolicy(
        context_budget_tokens=600,  # tiny on purpose: forces compaction every few turns
        trigger_ratio=0.8,
        target_ratio=0.5,
        max_summary_ratio=0.25,
        keep_recent_messages=4,
        retention="delete",  # aggressive: raw turns are physically deleted once summarized
    )
    llm = AnthropicMemoryLLM() if live else RuleBasedMemoryLLM()
    return AgentMemoryVault(db_path, summarizer=llm, extractor=llm, config=VaultConfig(policy=policy))
```

With a 600-token budget the thresholds are: trigger at 480 tokens (80%), target 300 tokens (50%), summary allowance 150 tokens (25%), and the 4 most recent messages are always kept verbatim. `retention="delete"` means compacted raw messages are removed from the database, not merely archived - the most aggressive setting, chosen to prove that facts do not depend on raw history.

Predict before you run: each turn adds roughly 25-40 tokens. Around which turn will the first compaction fire?

## Step 2: Run the 30-Turn Interview

```bash
python labs/lab_interview.py
```

Expected output (offline mode is fully deterministic, so yours should match exactly):

```text
turn live ctx_tok  use%  event
   1    2      30    5%  +name=Priya Raman
   2    4      66   11%  
   3    6      88   15%  +location=austin
   4    8     118   20%  +occupation=data engineer at a fintech startup
   5   10     150   25%  +prefers=trains over planes
   6   12     173   29%  +diet=vegetarian
   7   14     199   33%  +allergic_to=peanuts
   8   16     231   38%  +budget=$4,000 for the whole trip
   9   18     255   42%  +dislikes=early morning departures
  10   20     283   47%  +prefers=hiking +prefers=old bookshops
  11   22     319   53%  
  12   24     348   58%  +speaks=english +speaks=hindi
  13   26     371   62%  +timezone=cst
  14   28     402   67%  +favorite_city=kyoto
  15   30     427   71%  +must=keep the trip under 14 days
  16   32     469   78%  
  17    5     229   38%  COMPACT +dislikes=crowded tourist traps
  18    7     262   44%  
  19    9     293   49%  +location=denver (superseded 1)
  20   11     323   54%  
  21   13     348   58%  +prefers=aisle seats on long flights
  22   15     385   64%  
  23   17     409   68%  +prefers=small family-run inns
  24   19     440   73%  
  25   21     461   77%  +name=Pri (superseded 1)
  26    4     192   32%  COMPACT
  27    6     226   38%  +allergic_to=shellfish
  28    8     252   42%  
  29   10     290   48%  
  30   12     320   53%  

compactions run      : 2
messages compacted   : 48
raw rows still stored: 12 of 60
live buffer messages : 12
context now          : 320/600 tokens
rolling summary (head):
  [12 earlier points condensed]
  - user: I'm in the CST timezone.
  - user: My favorite city is Kyoto.
  - user: I must keep the trip under 14 days.
fact history (supersessions):
  location: austin -> denver
  name: Priya Raman -> Pri

=== new process, new session: reopening interview.db ===
  allergic_to      peanuts, shellfish
  budget           $4,000 for the whole trip
  diet             vegetarian
  dislikes         crowded tourist traps, early morning departures
  favorite_city    kyoto
  location         denver
  must             keep the trip under 14 days
  name             Pri
  occupation       data engineer at a fintech startup
  prefers          aisle seats on long flights, hiking, old bookshops, small family-run inns, trains over planes
  speaks           english, hindi
  timezone         cst
recall:
  'what name should I use for the user'          -> name=Pri (0.56)
  'which foods is the user allergic to'          -> allergic_to=peanuts (0.74); allergic_to=shellfish (0.72)
  'where does the user live'                     -> location=denver (0.64)
  'how does the user prefer to travel by train'  -> prefers=trains over planes (0.56); prefers=hiking (0.53)
  'what is the trip budget'                      -> budget=$4,000 for the whole trip (0.63)
  'favorite programming language'                -> favorite_city=kyoto (0.44); speaks=hindi (0.39)
  'stock market news today'                      -> (nothing relevant)
memory block injected into session-002 system prompt:
  <user_facts>
  - allergic_to: peanuts
  - allergic_to: shellfish
  </user_facts>
```

Columns: `live` is the number of messages still in the buffer, `ctx_tok` is summary tokens plus live-message tokens, `use%` is that as a share of the 600-token budget. `COMPACT` marks the turn on which a background compaction was scheduled; `+predicate=object` lists facts extracted from the user's message on that turn.

## Step 3: Read the Compaction Trace

Work through the trace and check each number against the policy.

**Turns 1-16: the buffer grows.** Two messages per turn. Turn 16 ends at 469 tokens (78%) - just under the 480-token trigger, so nothing happens. Notice turns 2, 11 and 16 extract nothing: "I want help planning a two week trip" and "Can you remind me what the weather is like...?" are not durable first-person facts (the second is a question), so the extractor correctly ignores them.

**Turn 17: first compaction.** The user message pushes usage to 482 tokens (>= 480), `maybe_schedule` starts a background task, and the lab drains it before writing the assistant reply. The condenser kept the last 4 messages, folded the other 29 into a 145-token summary (under the 150-token allowance), deleted those 29 rows, and usage dropped to 217; after the assistant reply it is 229 tokens (38%) with 5 live messages. That is the hysteresis gap at work: the next compaction is ~8 turns away, not 1.

**Turn 19: supersession.** "Actually, I moved to Denver last month" extracts `location=denver` (the rule-based extractor strips the "last month" filler). Because `location` has cardinality `one`, the old `austin` row is moved to `fact_history` and removed - `(superseded 1)`. Turn 25 does the same for the name.

**Turn 26: second compaction**, this time triggered by the assistant's reply (492 tokens). 23 live messages minus 4 kept = 19 compacted.

**Turn 27: accumulation.** "I'm allergic to shellfish as well" adds a second `allergic_to` value - cardinality `many` - and `peanuts` is untouched.

**The summary is lossy; the facts are not.** Look at the rolling summary head: `[12 earlier points condensed]`. To stay within its 150-token allowance the summarizer has already dropped the oldest bullets, including "my name is Priya Raman" and "I'm allergic to peanuts". If the agent relied on the summary alone, it would have forgotten the allergy by turn 26. The fact store still has it, which is the core argument of this module.

**New process, new session.** The second half reopens the same database file with a fresh `AgentMemoryVault` (new connections, cold vector index) and queries session `session-002`, which has no messages at all. The profile is complete, recall finds the right facts, `'stock market news today'` returns nothing (all scores below `min_score=0.3`), and the memory block injected into the new session's system prompt contains only the facts relevant to "booking dinner tonight - any food allergies?".

One result deserves a closer look: `'favorite programming language' -> favorite_city=kyoto (0.44); speaks=hindi (0.39)`. The user never mentioned a programming language, yet two facts pass the threshold. The offline `HashingEmbedder` is *lexical*: "favorite" overlaps `favorite_city`, and "language" overlaps the `speaks` gloss ("speaks language languages"). This is the expected failure mode of a lexical embedder; Lesson 5 discusses how to measure it and when to switch to a semantic embedder.

## Step 4: Verify Persistence Directly in SQLite

Never trust a memory system's own report of what it stored. Write the database to a known path and inspect it read-only:

```bash
python labs/lab_interview.py --db /tmp/m06_interview.db > /dev/null
python labs/inspect_db.py /tmp/m06_interview.db
```

```text
journal_mode : wal
sessions         1
messages         12
summaries        2
facts            19
fact_history     2
execution_nodes  0
summaries (id, level, tokens, covers_through_message_id):
   (1, 0, 145, 29)
   (2, 0, 140, 48)
oldest live message id: 49
facts with embeddings : 19
single-valued keys    : budget=$4,000 for the whole trip, diet=vegetarian, favorite_city=kyoto, location=denver, name=Pri, occupation=data engineer at a fintech startup, timezone=cst
```

What to confirm:

* `journal_mode : wal` - set by the store on every connection.
* Only 12 message rows remain, and the oldest live id is 49: summary 2 covers messages 1-48 (`covers_through_message_id = 48`).
* Both summaries are level 0: the rule-based summarizer always fits its allowance, so the hierarchical re-summarization path was not needed. (The test suite forces that path with a deliberately verbose summarizer.)
* 19 facts, all with embeddings from the current embedder (`hashing-v1-512`), and exactly one value per single-valued key.
* `fact_history` has the two supersessions.

## Step 5: Latency, Rollback and Crash Recovery

```bash
python labs/lab_reliability.py
```

Sample output (the Part A timings depend on your machine and load; Parts B and C are deterministic):

```text
== Part A: recall latency over 1000 facts ==
cold load (SQLite -> numpy): 31.4 ms
warm recall  p50=0.266 ms  p95=0.363 ms  p99=0.413 ms  mean=0.268 ms
budget check : p95 < 5 ms -> PASS

== Part B: rollback on injected failure ==
before: messages=1 facts={'name': ['Ana'], 'location': ['porto']} indexed=2
observe raised: simulated crash at turn.after_facts
after : messages=1 facts={'name': ['Ana'], 'location': ['porto']} indexed=2
state unchanged: True
recall still says: ['location=porto']

== Part C: execution tree survives a worker crash ==
worker-1 crashed with 'reserve' RUNNING
  plan     plan       succeeded  {'goal': 'book a ryokan in Kyoto'}
    search   tool_call  succeeded  {'hits': 12, 'tool': 'search_inns'}
    reserve  tool_call  running    {'idempotency_key': 'rsv-7-1', 'tool': 'reserve'}
worker-2 resumes 'reserve' with idempotency_key=rsv-7-1
resumable after recovery: []
```

**Part A** seeds 1,000 facts, invalidates the index to simulate a fresh process, and times the cold load (SQLite rows -> numpy matrix) separately from warm recall. Cold load is a one-off cost per user per process (or per TTL expiry); warm recall is what sits in your request path, and it sits more than an order of magnitude under the 5 ms budget. Try `--facts 5000 --queries 2000`: warm recall scales linearly with fact count (one mat-vec), so expect roughly 1 ms at 5,000 facts.

**Part B** installs a fault hook that raises inside the turn's transaction *after* the message and facts were written but *before* commit. The observe call raises, and the before/after snapshots of message count, profile and index size are identical: the message, the `location=madrid` fact, the supersession of `porto` and the new allergy all rolled back together, and the in-memory index never saw them because it is only updated after a successful commit.

**Part C** persists an execution tree, closes the first store mid-`reserve` (the "crash"), then opens a second store, rebuilds the tree from rows, finds the `running` node, and resumes it with the idempotency key that was stored *before* the side effect. That key is what makes the retry safe against the external booking API.

## Debugging Notes

**No `COMPACT` ever appears.** Your budget is too large relative to the conversation, or `trigger_ratio` was raised. Print `vault.config.policy.trigger_tokens` and compare it with `ctx_tok`.

**Compaction fires on almost every turn.** The gap between `trigger_ratio` and `target_ratio` is too small, or `keep_recent_messages` keeps so many large messages that the target cannot be reached. The `CompactionPolicy` validator rejects `target >= trigger`, but a 0.80/0.78 configuration is legal and wasteful. Check `vault.manager.condenser.reports` for small `compacted_messages` values.

**Output differs between runs.** You ran with `--no-drain`. Without draining, the background compaction races the next write, so which messages land in the snapshot depends on thread scheduling. That is the real production behaviour - correctness does not depend on the interleaving, but the printed trace does.

**`--live` prints different facts and summaries.** Expected. Claude normalizes differently (it may write `location = Denver, CO`), produces abstractive summaries, and usually fits more into the 150-token allowance. The invariants still hold: compaction triggers at 80%, facts survive pruning, single-valued keys are superseded. Live mode costs a few cents per run at $4/$20 per million input/output tokens.

**A fact you expected is missing.** The rule-based extractor only handles first-person declaratives with known phrasings ("I live in", "I'm allergic to", "my budget is"). Paraphrases such as "Denver is home now" are missed - that is what the LLM extractor is for. Call `await RuleBasedMemoryLLM().extract_facts(text, [])` on the sentence to see what it produces.

**`StoreError: ... database is locked`.** Another process holds a write transaction longer than `busy_timeout_ms` (5 s). In this lab it usually means a second copy of the script is writing the same `--db` file, or an interactive `sqlite3` shell has an open transaction. The inspection script opens the file read-only (`mode=ro`) for this reason.

**`ValueError: SQLiteMemoryStore needs a file path`.** `:memory:` databases are per-connection, and the store uses one connection per thread, so each thread would see a different empty database. Use a temporary file.

**Recall returns a plausible but wrong fact.** Print scores with `min_score=-1` to see the whole ranking. Lexical overlap ("favorite", "language") is the usual cause; adjust predicate glosses, raise `min_score`, or switch to `SentenceTransformerEmbedder` - the index re-embeds stored facts automatically when the `embedder_id` changes.

## Extensions

1. Run with `--live` and compare the Claude summary against the extractive one. Which facts did Claude's summary keep that the rule-based one dropped?
2. Change `retention` to `"archive"` and rerun the inspection: `messages` keeps all 60 rows, with `archived_by` pointing at the summary that absorbed each one.
3. Lower `max_summary_ratio` to 0.1 and add a summarizer that ignores the budget (copy `VerboseSummarizer` from the tests) to watch a level-1 summary appear.
4. Add a turn such as "I'm not vegetarian anymore" and decide how the extractor and store should represent a *retraction* rather than a replacement.
