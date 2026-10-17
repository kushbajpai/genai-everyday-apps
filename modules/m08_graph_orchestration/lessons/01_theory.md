# Graph-Based Orchestration: State Machines, Checkpoints and Human-in-the-Loop

Module 7 gave you a single agent: a model, a tool loop, and a context window. That's enough for a chat assistant. It isn't enough for a workflow that refunds money, migrates a production database or files a regulatory report. Those workflows have to branch, loop, stop for a person and come back, survive a deploy partway through, and produce an audit trail someone can defend. This lesson explains the architecture that makes that possible. You model the workflow as an explicit, typed state machine, persist a snapshot after every step, and make human approval a first-class edge in the graph instead of a `while True: input()` hack.

The next lesson builds the engine in about 1,000 lines of Python, comments included. This lesson covers the *why*: the failure modes each design decision prevents.

## Why Linear Chains Break Down

A *chain* is a fixed pipeline: `prompt -> LLM -> parser -> tool -> LLM -> answer`. Each step's output feeds the next. Chains are easy to write and easy to read, which is why every framework starts with them. They break as soon as a workflow needs any of the following:

1. **Branching on model output.** "If the customer wants a refund, look up the order. If they're asking about shipping, check the tracking API. If it's spam, stop." A chain has one path. Developers bolt on `if` statements, and the pipeline turns into a tangle of nested conditionals with no single picture of the control flow.
2. **Loops.** "Draft the SQL. If the reviewer rejects it, redraft with their feedback, up to three times." A chain can't go backwards. People write a `for` loop *around* the chain and lose all intermediate state whenever the process exits.
3. **Waiting.** A human approval can take four minutes or four days. A chain runs inside one process and one call stack. You can't keep a Python stack frame alive for four days, and you shouldn't try.
4. **Partial failure.** Step 5 of 7 throws because the payment gateway timed out. In a chain the exception unwinds everything, and steps 1-4 (two LLM calls, one database read) run again on retry. That costs money. Worse, a step with a side effect, like sending an email, happens twice.
5. **Explainability.** "Why did the agent refund $189?" A chain leaves no structured trace of which branch it took or what the state looked like at each decision.

Here is the naive version of a refund agent, the kind that ships in a hackathon and pages someone in production:

```python
def handle(message: str, customer_id: str) -> str:
    intent = llm_classify(message)                # 1 LLM call
    if intent == "refund":
        order = db.get_order(extract_id(message))
        if order.total < 50:
            gateway.refund(order.id, order.total)  # side effect, no idempotency key
        else:
            input(f"Approve refund of {order.total}? ")   # blocks a worker thread forever
            gateway.refund(order.id, order.total)
        return send_email(customer_id, "refunded")        # side effect #2
    return "Sorry, I can only help with refunds"
```

Count the defects. Approval blocks a worker. A crash after `gateway.refund` and before `send_email` leaves the customer refunded but never told, and a retry refunds them twice. Nothing records *why* a decision was made. The `< 50` business rule sits inside control flow where no test can reach it on its own. You can't change the routing without editing the function.

The production alternative makes every one of these concerns explicit:

| Concern | Chain | State graph |
|---|---|---|
| Control flow | Implicit in code | Declared edges + routers, inspectable and drawable |
| Branching on LLM output | `if` on free text | Router on a *validated* structured field |
| Loops | Outer `for`, state lost on exit | Cycle edge back to an earlier node, bounded by a step limit |
| Waiting for a human | Blocked thread | Interrupt: persist and exit, resume later in any process |
| Failure mid-run | Restart from scratch | Resume from the last checkpoint |
| Audit | Log lines | Immutable per-step snapshots of the full state |

The rest of the lesson takes these one at a time.

## Graphs as State Machines: State, Nodes, Edges and Routers

A **state graph** is a finite-state machine where the "state" is a rich data structure instead of a single enum value. It has four ingredients.

**State.** A typed dictionary that travels through the graph. Every fact the workflow knows lives here: the customer message, the classification, the order record, the policy decision, the payment receipt, the audit log. Anything outside the state is either an input to a tool or a side effect. If a fact isn't in the state, the graph didn't know it.

**Nodes.** Functions `(state) -> partial_update`. A node reads whatever it needs and returns *only the keys it owns*. The triage node returns `{"triage": {...}}` and nothing else. Nodes are where work happens: LLM calls, database queries, tool invocations, pure business logic. Good nodes do one thing and can be unit-tested with a hand-built state dict.

**Edges.** Static transitions: "after `execute_payment`, always go to `notify`." Every node has exactly one way out, either a static edge or one conditional edge. Requiring a single exit makes the graph analyzable. At compile time you can prove that no node is a dead end, that every node is reachable, and that every route target exists.

**Routers (conditional edges).** Pure functions `(state) -> key` plus a *path map* `{key: node}`. A router never does I/O and never calls an LLM. It reads a field that a node already wrote and picks the next node:

```python
def route_after_policy(state: RefundState) -> str:
    return {
        Decision.AUTO_APPROVED: "pay",
        Decision.PENDING_HUMAN: "needs_human",
    }.get(Decision(state["decision"]), "respond")
```

Keeping routers pure is the most important structural rule in this module. Suppose a router called the LLM itself. Then the routing decision would be nondeterministic, unrecorded and impossible to replay. When the classification is a node that writes its result to state, the decision is checkpointed, so you can see exactly why the graph went left. Replay gives the same route, and you can *edit* the classification and re-route.

The path map is a contract too. If the router returns a key that isn't in the map, the engine raises a `RoutingError` instead of guessing. An LLM-produced label the code didn't anticipate becomes a loud failure, not a silent fall-through into the wrong branch.

**LLM output as the routing signal.** In agentic graphs the router's input is usually a classification produced by a model. The safe way to do that:

1. The classifier node calls the model with **structured outputs**. With `claude-opus-5-5`, that's `client.messages.parse(..., output_format=TriageResult)`, which constrains decoding to your Pydantic schema. You get an `Intent` enum, not prose to regex.
2. The node *post-validates* the result with deterministic code. Discard an order id the customer never typed (hallucination guard). Downgrade low-confidence refund classifications to a human queue.
3. The router switches on the enum.

Because `claude-opus-5-5` rejects sampling parameters (`temperature`, `top_p`, `top_k` return a 400), you can't buy determinism by setting temperature to zero. Older and other models expose those knobs. Here, determinism comes from the schema, the prompt and the guardrails, and tests replace the model entirely with a fake behind a `Protocol`.

## Typed State Schemas and Channel Reducers

If nodes return partial updates, something has to decide how an update merges into the existing state. That something is a **reducer**, declared per key (per *channel*) in the schema:

```python
class RefundState(TypedDict, total=False):
    customer_id: str                                          # replace (default)
    decision: str                                             # replace
    audit_log: Annotated[list[dict[str, Any]], append_list]   # accumulate
    errors: Annotated[list[str], append_list]                 # accumulate
```

A reducer is a pure function `reducer(current, update) -> new`. Three cover almost everything:

- **replace** (the default): last write wins. Right for facts with one owner, like `decision`.
- **append_list**: accumulate. Right for logs, messages and feedback. Two nodes can each append an audit entry without overwriting each other.
- **add_int**: counters. Right for `plan_attempts`, which drives a loop exit.

Why go to the trouble instead of letting nodes return the whole state?

1. **Ownership and blast radius.** A node that returns the full state can clobber fields it never meant to touch. A typical bug: a node copies the state at the start, another branch updates `decision`, then the first node writes back its stale copy. Partial updates plus reducers make ownership explicit.
2. **Parallelism.** When two branches run in the same super-step (LangGraph supports this; our teaching engine runs one node per step), both write concurrently. Without reducers, "last writer wins" turns into a race. With `append_list`, both writes land.
3. **External edits use the same semantics.** When a human approves a run, the approval is written through the *same* reducers, so `audit_log: {...}` appends rather than replacing the log. There is one write path for nodes, humans and replays.
4. **Validation at the source.** Updates go through a single `apply()` function, so it can reject unknown keys and values that aren't JSON-serializable *at the node that produced them*. Otherwise you'd hit an obscure serialization error three steps later at checkpoint time.

**Choose JSON types for state.** Checkpoints are serialized. Keep state to JSON-native types (str, int, float, bool, None, list, dict) and store Pydantic models as `model_dump(mode="json")`. Represent money as **integer cents**: `0.1 + 0.2 != 0.3`, and a float in a refund path will eventually be off by a cent. TypedDict gives you static typing for the shape. Pydantic validates domain objects at the edges, for example `Order.model_validate(state["order"])` inside the policy node.

**Pitfall: mutating state in place.** If a node does `state["audit_log"].append(...)` and the engine handed it a reference to the checkpointed dict, the mutation leaks into history. That corrupts time travel in a way you'll spend a day debugging. The engine gives each node a deep copy, and reducers must never mutate their inputs.

## Cycles, Termination and the Recursion Limit

Cycles are why we bother with graphs. Agent workflows are full of them: plan -> critique -> replan, call tool -> observe -> call tool, draft -> review -> redraft. A cycle is an edge from a later node back to an earlier one, usually through a conditional router:

```text
[plan_migration] -> [assess_risk] -> [await_approval] --revise--> [plan_migration]
```

Every cycle needs **two independent exits**:

1. **A semantic exit.** The router leaves the loop when the work is done: approved, tests pass, the reviewer is satisfied. Base it on state the loop updates, for example `plan_attempts < MAX_PLAN_ATTEMPTS`, enforced with an `add_int` counter channel that the router reads.
2. **A mechanical backstop.** The engine counts steps per invocation and fails the run with `GraphRecursionError` when it passes `max_steps`. This catches the case where the semantic exit has a bug, or the LLM keeps producing output that sends the router back. Without the backstop, a logic error becomes an infinite loop that bills you $20 per million output tokens until someone notices.

When the backstop trips, the engine writes a `failed` checkpoint before raising. The run is now an inspectable artifact. You can read the last 50 steps of state, find out why the router never exited, fix the code and `resume`.

Size `max_steps` from the graph's structure: the longest acyclic path plus `max_iterations x cycle_length`, with some headroom. The refund graph has at most 7 node executions, so `max_steps=25` is generous. A planning loop with three attempts and a three-node cycle needs about 15.

## Checkpointing and Durable Execution

A **checkpoint** is an immutable snapshot written after every step:

```text
(thread_id, seq) -> { values, next_node, status, source, parent_id, node, interrupt, error }
```

- `thread_id` is the run id. It's stable for the life of the workflow and becomes the seed for idempotency keys.
- `seq` is a per-thread monotonic counter. The **head** of a thread is the checkpoint with the highest `seq`.
- `values` is the full state after the step.
- `next_node` is where execution continues. `None` means the run is finished.
- `status` is `pending`, `interrupted`, `completed` or `failed`.
- `source` records why it was written: `input`, `loop` (a node ran), `interrupt`, `update` (external edit), `fork` (replay) or `error`.
- `parent_id` points to the previous checkpoint, so history forms a tree.

With per-step checkpoints, **execution becomes a pure function of the head**: load the head, run `next_node`, apply the update, route, write a new head, repeat. That property buys four things:

1. **Crash recovery.** If the process dies after step 3, the head still says "next: step 4". Any process can pick it up.
2. **Suspension.** To wait for a human, write a head that says "interrupted before X" and *return*. No thread blocks and no memory is held. The run costs zero compute while it waits.
3. **Audit.** The history is a complete, ordered record of every state the workflow passed through, with the node that produced each one.
4. **Time travel.** Any historical checkpoint can be a starting point (next section).

**Why snapshots and not an event log?** Event sourcing (store only updates and rebuild state by folding) is more compact, but it needs every reducer to be stable forever and makes reads O(history). Full snapshots cost storage, which is cheap, and give O(1) reads of any point in time. LangGraph's checkpointers store snapshots plus pending writes. Ours stores snapshots.

**Choosing a backend.** SQLite in WAL mode is a solid default for a single host. Readers like dashboards and `status` commands don't block the writer, and `BEGIN IMMEDIATE` gives you an atomic check-then-insert across *processes*. With several hosts, use Postgres with the same table shape. Redis is fine as a cache, but don't make it the system of record for approvals.

**Optimistic concurrency.** Two operators click "Approve" on the same run at the same moment. Both load head `run-42:0005`, both resume, and both execute the payment node. The fix is a compare-and-swap on the head. Every write says "I expect the head to be X", and the checkpointer refuses with `ConcurrentUpdateError` if someone else already wrote X+1. Exactly one approver wins, and the loser gets a clear error instead of a duplicate side effect. Inside a transaction this costs one indexed `SELECT`.

**Schema evolution.** Checkpoints outlive deploys. A run paused on Friday resumes on Monday against new code. Version the checkpoint format (`schema_version` column) and refuse to load versions you don't understand. Make state-schema changes additive: new channels are optional, and old channels are never repurposed. When you must rename or remove a node, migrate paused runs whose `next_node` points at it, or drain them first. This is the most commonly forgotten operational cost of durable workflows.

## Time-Travel Debugging and Replay

Once every step is a snapshot, "what if?" becomes a supported operation:

- **Inspect.** `get_history(run_id)` lists every checkpoint. Read the exact state the policy node saw when it made a bad decision. This is far better than reconstructing it from logs.
- **Replay.** `replay(run_id, checkpoint_id)` *forks* from a historical checkpoint and re-executes from its `next_node`. The original branch isn't touched. A `fork` checkpoint whose parent is the historical one becomes the new head, so history stays a tree you can audit.
- **Replay with edits.** `replay(run_id, cp, update={...})` patches state at the fork point. Use it to re-run a bad classification with the corrected label, or to test what would have happened with a different refund amount.

```text
 0001 input -> 0002 triage -> 0003 lookup -> 0004 policy -> 0005 interrupt -> 0006 update
   -> 0007 human_approval -> 0008 execute_payment -> 0009 notify (completed)
                                   ^
                                   +-- 0010 fork (parent 0007) -> 0011 execute_payment -> 0012 notify
```

Two facts about replay will bite you if you forget them.

**1. Replay re-executes side effects.** A replay from before `execute_payment` *calls the payment node again*. If that node isn't idempotent, time travel is a double-charge button. The next H2 covers this.

**2. Replay re-reads the world.** Nodes that query external systems see the *current* world, not the world as it was. In the refund graph, replaying a fully refunded run from the triage step re-reads the order, finds a refundable balance of zero, and the policy node now *denies* the refund. That's correct behavior, and it surprises people. If you need hermetic replays for debugging, record tool responses in state (or a side table keyed by checkpoint) and have nodes read the recording in replay mode. LLM calls have the same property: replaying a classifier node calls the model again and may get a different answer. For forensic replays, prefer forking from the checkpoint *after* the classification and editing state, rather than re-running the model.

Replay also honors interrupt gates. A fork from before the approval gate halts at the gate again, because a fork must not be a way around the approval. A fork from *after* the approval carries the recorded approval in its state, so it proceeds.

## Human-in-the-Loop Patterns: Interrupts, Approval Gates and State Editing

Human-in-the-loop (HITL) is where graph orchestration pays for itself. There are four patterns, all built on interrupt-and-resume.

**1. Static interrupt (`interrupt_before=[node]`).** The engine halts *before* running the gate node, writes an `interrupt` checkpoint, and returns `status=interrupted`. Use this for unconditional gates: "every migration reaches `await_approval`". Conditional gating comes from routing. In the refund graph, only refunds of $50 or more route to `human_approval`, and that node is in `interrupt_before`.

**2. Dynamic interrupt (raise inside a node).** The node decides at runtime that it needs a human and raises `NodeInterrupt(reason, payload)`. The engine discards the node's partial work and records the interrupt with its payload, such as the question to show the reviewer. On resume the node runs again *from the top*. Code before the raise must therefore be idempotent, and the node must check state for the answer. LangGraph's `interrupt(value)` / `Command(resume=...)` is the same pattern with sugar: on resume, `interrupt()` returns the human's answer instead of raising.

**3. Approve / reject with feedback (a cycle through the human).** The reviewer doesn't just say yes or no. They can say "no, and here's why". The rejection feedback is appended to a `feedback` channel and the router sends the run back to the planner, which must address it. This is the pattern for anything generative: SQL, contracts, outbound emails. A counter channel bounds it.

**4. State editing before continuation (`update_state`).** The reviewer *fixes* the state: corrects the refund amount, changes the classification, removes a dangerous statement. The edit is written as a new `update` checkpoint through the normal reducers, so it's auditable ("who changed the amount from $189 to $150?"). With `as_node="X"`, the engine treats the edit as if node X had produced it and re-routes from X. That's how an operator can say "treat this as approved" or "send this to the notify step".

The resume API is one call:

```text
resume(run_id, update={"approval": {"approved": true, "reviewer": "alice", ...}})
  = update_state(run_id, approval)            # new 'update' checkpoint (audited)
  + run from head, bypassing the gate once    # calling resume IS the approval
```

**Security rules for gates** (each one blocks a real incident class):

- **Bypass only from an `interrupted` head.** If a crash leaves a `pending` head whose next node is the gate, resuming it must halt at the gate again. A crash must never be a route around approval.
- **Defense in depth at the side effect.** The payment node re-checks `decision in {auto_approved, human_approved}` and refuses otherwise, even though the router already checked. A buggy `update_state` can route anywhere. The node that moves money must protect itself.
- **Record identity.** `approve()` requires a reviewer id and stores it with a timestamp in state. "Approved by nobody at unknown time" fails audit.
- **Validate that the run is actually waiting.** `approve()` on a completed run raises `RunNotResumableError`. `approve()` on a run that isn't parked at the gate raises `RunNotAwaitingApprovalError`.
- **Deterministic rules decide whether a gate applies, not the model.** In the migration lab, the LLM's risk assessment is advisory. Static SQL rules (DROP, RENAME, UPDATE without WHERE) force the gate even when the model says "low". The model can add caution. It can never remove it.

**Notification and SLA.** In production, the interrupt is also an event. Publish "run X awaits approval" to a queue so a Slack bot, ticketing system or approval UI can pick it up. Add a timeout policy: escalate after N hours, auto-reject after M days. Expiry is just a scheduled job calling `reject(run_id, reviewer="system:timeout", reason=...)`. It's another resume.

## Side Effects, Idempotency and Exactly-Once Illusions

A checkpointed graph gives you **at-least-once** node execution. A node can run more than once for its effect:

1. The process crashes after the gateway charged and before the checkpoint was written.
2. A timeout fires, the retry policy re-runs the node, but the first request actually succeeded on the server (the "lost response" case).
3. An operator replays from a checkpoint before the node.
4. A dynamic interrupt re-runs a node from the top on resume.

No checkpointing scheme fixes this on its own. Writing the checkpoint and calling the gateway can't be one atomic operation, because they're different systems. The only robust answer is **idempotency at the side-effecting system**, keyed by something stable across all four scenarios:

```text
idempotency_key = f"refund:{run_id}:{order_id}"
```

The run id is stable across resume, retry and replay. The order id scopes the key to one refund per order per run. The gateway (Stripe, Adyen and most serious processors support this natively) stores `key -> (request_fingerprint, response)`:

- same key + same parameters -> return the stored response; no new money moves (`replayed=True`)
- same key + different parameters -> `IdempotencyConflictError`; this is a caller bug, so fail loudly

Apply the same idea to every side effect in the graph:

| Side effect | Idempotency mechanism |
|---|---|
| Payment | Processor idempotency key from `run_id` + `order_id` |
| Ledger update (`refunded_cents += x`) | `INSERT OR IGNORE` keyed by `payment_id`, same transaction as the update |
| Customer email | Transactional outbox keyed by `run_id:outcome`; a relay delivers each row once |
| DB migration | `schema_migrations` row keyed by `migration_id` with a hash of the statements |

**Pitfalls:**

- Using a random UUID per *call* as the key. That's not idempotency, it's a unique id per attempt.
- Using a timestamp in the key. Two retries a millisecond apart get different keys.
- Making the key too coarse (`order_id` alone). A legitimate second partial refund on the same order in a *new* run would be swallowed.
- Treating "the router already checked" as protection. Routers protect the happy path. Idempotency and guards in the node protect against everything else.

## A Production Workflow as an ASCII State Graph

Here is the complete `CustomerRefundGraph` you'll build in the assignment, with the run states it moves through:

```text
                                  START
                                    |
                                    v
                     +------------[triage]---------------------+  LLM classifier
                     |   refund_request / order_status          |  (structured output)
                     |              v                           |  other / no order id /
                     |       [lookup_order]--------------------+|  classifier refused
                     |              | refund   not found /     ||
                     |              v          status only     ||
                     |      [evaluate_policy]-----------------+||
                     |        |           |       denied      |||
                     |  < $50 |           | >= $50            |||
                     |        |           v                   |||
                     |        |   ((interrupt_before))        |||
                     |        |    [human_approval]------+    |||   status = interrupted
                     |        |      |  approved   rejected   |||   checkpoint persisted,
                     |        v      v               |   |    |||   process exits
                     |     [execute_payment]         |   |    |||
                     |        |   idempotency key    |   |    |||
                     |        |   refund:{run}:{ord} |   |    |||
                     |        v                      v   v    vvv
                     +----> [notify] <------------------------+
                               |   outbox dedupe key {run}:{outcome}
                               v
                              END                  status = completed
```

Read it like an operator:

- **Every arrow is a router decision recorded in a checkpoint.** You can answer "why did run `r-big` reach `human_approval`?" by reading the `decision` and `decision_reason` channels in checkpoint `r-big:0004`.
- **There is exactly one place money moves**, guarded three times: by the router, by the gate, and by the node's own decision check. It also carries an idempotency key.
- **There is exactly one place the run waits.** While it waits, it's a row in SQLite, not a thread.
- **Every failure path ends in `notify`.** The customer always hears something, and the notification records the outcome even when the outcome is "we couldn't process this".

In the next lesson you'll implement the engine that runs this diagram: `StateGraph`, `CompiledGraph`, the reducers, the SQLite checkpointer with compare-and-swap writes, interrupts, `update_state` and `replay`. You'll also see the same graph expressed in LangGraph, so you can move between the two.
