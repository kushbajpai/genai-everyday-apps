# Benchmark Solution: CustomerRefundGraph and Its Test Harness

This is the reference implementation of the assignment, from `src/m08_graph_orchestration/refund/`, running on the engine from lesson 2. Read it after you've attempted your own. Every block is the shipped code, and the prose explains the decisions that move a solution from "Pass" to "Production-Ready" on the rubric.

## Solution Architecture

```text
refund/
  models.py         TriageResult, Order, PaymentReceipt, Notification, Decision, RefundState, RefundOutcome
  triage.py         TriageClassifier (LLM + guardrails), KeywordTriageLLM (offline fake)
  repository.py     OrderRepository protocol, SqliteOrderRepository (orders + applied_refunds)
  payments.py       PaymentGateway protocol, SqliteLedgerGateway (idempotency keys), errors
  notifications.py  Template + LLM notification generators, SqliteOutbox (dedupe)
  graph.py          node factories, pure routers, build_refund_graph(), CustomerRefundGraph facade
```

Four SQLite files make up the durable world. `from_sqlite(data_dir)` wires them together:

| File | Owner | Purpose |
|---|---|---|
| `checkpoints.db` | engine | one row per step per run; the source of truth for run state |
| `orders.db` | repository | orders and `applied_refunds` (dedupes balance updates) |
| `payments.db` | gateway stand-in | refund ledger keyed by idempotency key |
| `outbox.db` | notifier | queued customer messages keyed by `run:outcome` |

Dependencies are injected as a `RefundTools` dataclass, and nodes are built by factories (`make_triage_node(tools)`, ...). That avoids module-level globals. Every test builds its own isolated world in `tmp_path`, and the same graph code runs against fakes or production adapters.

## Domain Models and State Schema

@@include src/m08_graph_orchestration/refund/models.py | class TriageResult(BaseModel): | confidence: float = Field(ge=0.0, le=1.0)@@

`TriageResult` is the LLM's output contract. `extra="forbid"` becomes `additionalProperties: false` in the JSON schema that `messages.parse` sends. The `Field(description=...)` text goes to the model as well, so it doubles as prompt documentation. `requested_amount_cents: int | None` lets `None` mean "full refund", which is a different business case from "zero".

@@include src/m08_graph_orchestration/refund/models.py | class Decision(StrEnum): | errors: Annotated[list[str], append_list]@@

Design notes:

- `Decision` is a `StrEnum`, so its values serialize into checkpoints as plain strings and compare equal to them (`"auto_approved" == Decision.AUTO_APPROVED`).
- `APPROVED_DECISIONS` is the *single* definition of "money may move". The payment node checks it.
- Only `audit_log` and `errors` have reducers. Every other channel has exactly one owning node, and last-write-wins is the honest semantics for it.
- Domain objects are stored as dicts (`model_dump(mode="json")`) and re-validated where they're consumed (`Order.model_validate(state["order"])`). The state stays JSON, and the business logic still works with typed objects.

## Triage and Order Lookup Nodes

@@include src/m08_graph_orchestration/refund/graph.py | def make_triage_node | return triage@@

The node distinguishes two failure classes. **Transient** LLM errors (rate limit, timeout, 5xx) propagate, and the node's `RetryPolicy(max_attempts=3, initial_backoff_s=0.2)` retries them. **Permanent** errors (refusal, invalid output) are *handled*. The run falls back to `intent=other`, records the error, and the customer is told a human will reply. Crashing the run on a refusal would leave the customer with no answer.

@@include src/m08_graph_orchestration/refund/graph.py | def route_after_triage | return "evaluate"@@

Authorization lives in the lookup node: an order that exists but belongs to another customer gets *exactly* the "not found" treatment. Saying "that order isn't yours" confirms the order id exists, which is an enumeration leak. The order history is loaded for the policy and for a human reviewer's context, even though the reference policy doesn't use it.

## Policy Evaluation and the Approval Gate

@@include src/m08_graph_orchestration/refund/graph.py | def make_policy_node | return evaluate_policy@@

The threshold check is `amount < threshold_cents`, so **exactly $50.00 (5000 cents) goes to a human**. That boundary is the spec's most likely off-by-one, and it has its own test. The policy node is pure: no I/O, no retries, and fully unit-testable. The threshold is a constructor argument, so a policy change is configuration, not code.

@@include src/m08_graph_orchestration/refund/graph.py | def route_after_policy | return "pay" if state["decision"] == Decision.HUMAN_APPROVED else "respond"@@

`human_approval` is wired with `interrupt_before=[HUMAN_GATE]`, so the engine halts *before* it. By the time the node runs, `approve()`/`reject()` has written `approval` into state. The node's only job is to turn that decision into `decision` + `audit_log`. If someone calls `graph.resume()` directly without writing a decision, the node raises `NodeInterrupt` and the run re-parks at the gate instead of defaulting to approve or reject (`test_resume_without_decision_reinterrupts`).

## Payment Execution and Idempotency

@@include src/m08_graph_orchestration/refund/graph.py | def make_payment_node | return execute_payment@@

Three layers of protection surround the only node that moves money:

1. **Precondition guard.** It raises `PermissionError` unless the decision is approved, whatever the router did. `test_payment_node_refuses_unapproved_decision` uses `update_state(..., as_node=...)` to force a run onto the payment node with a `denied` decision and asserts that no refund is issued.
2. **Idempotency key** from `ctx.thread_id` (the run id) and the order id. It's stable across retry, resume and replay.
3. **Idempotent ledger update.** `record_refund` does `INSERT OR IGNORE` into `applied_refunds` keyed by `payment_id`, in the same transaction as `refunded_cents += amount`.

A permanent decline (`PaymentDeclinedError`) is *handled*, routing to `notify` with a "payment failed" message. A transient error propagates to the retry policy.

The gateway side, with processor semantics modeled on Stripe-style idempotency:

@@include src/m08_graph_orchestration/refund/payments.py | def refund_idempotency_key | return f"refund:{run_id}:{order_id}"@@

@@include src/m08_graph_orchestration/refund/payments.py |     def refund(self, *, order_id | logger.info("refund issued key +8@@

The request fingerprint (`sha256` of order, amount and currency) lets the gateway tell a *retry* (same key, same request, so return the cached receipt) from a *bug* (same key, different request, so `IdempotencyConflictError`). The `payment_id` is derived from the key, which keeps lab output deterministic. A real processor assigns its own. `BEGIN IMMEDIATE` makes "check key, then insert" atomic across processes.

## Notification Generation and the Outbox

@@include src/m08_graph_orchestration/refund/graph.py | def _notification_facts | return notify@@

The notifier receives **facts** computed from state, never the raw conversation. The outcome precedence (payment → payment error → rejection/denial → status → not found → missing id → acknowledged) is deterministic and covers every terminal path in the graph. The outbox dedupe key is `run_id:outcome`. A replay that ends in the same outcome doesn't send a second email, and a replay that legitimately changes the outcome (a correction) does.

The LLM variant writes friendlier copy but has to *prove* it kept the facts:

@@include src/m08_graph_orchestration/refund/notifications.py | class LLMNotificationGenerator: | return draft@@

If the draft omits the exact order id or the exact amount string, the template is used instead. Models paraphrase "$189.00" into "your refund", and a customer email without the amount generates a support ticket.

@@include src/m08_graph_orchestration/refund/notifications.py |     def enqueue( | return cur.rowcount == 1@@

## The CustomerRefundGraph Facade

@@include src/m08_graph_orchestration/refund/graph.py | class CustomerRefundGraph: | checkpoint_id=result.checkpoint_id, +1@@

API decisions:

- **`approve`/`reject` validate before resuming.** Completed → `RunNotResumableError`. Not parked at the gate → `RunNotAwaitingApprovalError`. An empty reviewer, or an empty rejection reason (it goes to the customer), → `ValueError`.
- **The decision and an audit entry are written in one `update_state` through reducers**, then the run resumes. Checkpoint `:0006` in the history is the human's signature.
- **Races are handled by the checkpointer, not the facade.** Two `approve` calls that both pass validation still serialize on the compare-and-swap head write, and the loser gets `ConcurrentUpdateError`.
- **`RefundOutcome` is derived from the head checkpoint**, so `status()` in any process gives the same answer as the call that produced it.
- **`from_sqlite`** wires offline fakes by default (`KeywordTriageLLM`, the template notifier). Production passes `TriageClassifier(AnthropicStructuredLLM())` and `LLMNotificationGenerator(...)`, as `labs/refund_cli.py --live` does.

## The Pytest Harness

`tests/test_refund_graph.py` covers every edge case from the assignment. Each test gets a fresh `tmp_path` world from the `refund_service` fixture, and `ANTHROPIC_API_KEY` is removed by an autouse fixture so nothing can reach the network. The suite runs in about 2 seconds.

The boundary test:

@@include tests/test_refund_graph.py | def test_exactly_fifty_dollars_requires_human | assert _gateway(refund_service).refund_count() == 0@@

Interrupt in one instance, resume in another. Two `CustomerRefundGraph.from_sqlite` instances share nothing but the files on disk:

@@include tests/test_refund_graph.py | def test_large_refund_pauses_then_resumes_in_new_engine_instance | svc_b.approve("big", reviewer="bob")@@

Time travel cannot double-charge:

@@include tests/test_refund_graph.py | def test_replay_from_before_payment_does_not_double_charge | assert refund_service.tools.outbox.count("cust-ada") == 1@@

The lost-response failure injection, the classic double-charge trap:

@@include tests/test_refund_graph.py | class CommitThenTimeoutGateway: | assert svc.tools.orders.get_order("ORD-1001").refunded_cents == 2_000@@

Coverage map:

| Edge case (assignment table) | Test |
|---|---|
| 1 $49.99 auto | `test_just_below_threshold_auto_approves`, `test_small_refund_is_auto_approved_paid_and_notified` |
| 2 exactly $50 | `test_exactly_fifty_dollars_requires_human` |
| 3 new-instance resume | `test_large_refund_pauses_then_resumes_in_new_engine_instance` |
| 4 rejection | `test_rejection_path_never_pays_and_notifies_customer` |
| 5 double approve | `test_large_refund_...` (last assertion), `test_approve_validation` |
| 6 approver race | `test_concurrent_approvals_only_one_wins` |
| 7 replay before payment | `test_replay_from_before_payment_does_not_double_charge` |
| 8 replay re-reads world | `test_replay_full_refund_from_start_is_denied_by_policy`, `test_replay_from_triage_reevaluates_against_current_world` |
| 9 lost response | `test_retry_after_lost_response_is_safe` |
| 10 decline | `test_declined_payment_routes_to_notification` |
| 11-12 policy denials | `test_policy_denials` |
| 13 other customer's order | `test_other_customers_order_is_not_found` |
| 14 no order id | `test_non_refund_intents` |
| 15-16 refusal / invented id | `test_llm_classifier_via_scripted_fake_and_refusal`, `test_low_confidence_refund_is_downgraded` |
| 17 resume without decision | `test_resume_without_decision_reinterrupts` |
| payment guard | `test_payment_node_refuses_unapproved_decision` |

`tests/test_engine.py` covers the engine itself: reducers, cycles, the recursion limit, compile-time validation, retries, interrupts (static, dynamic and crash-safe), `update_state(as_node=...)`, replay forks and checkpointer concurrency on both backends. `tests/test_migration_and_llm.py` covers the lab workflow and the Anthropic adapter. The adapter tests use a fake client that asserts the request shape: model id, `output_format`, `output_config.effort` and the absence of sampling parameters.

Run it:

```bash
cd /path/to/repo
python -m pytest modules/m08_graph_orchestration/tests
```

```text
.................................................                        [100%]
49 passed
```

## Running the Solution End to End

`labs/refund_cli.py` is the operator CLI. Each command is a fresh process.

```bash
cd modules/m08_graph_orchestration
export M08_LAB_DIR=/tmp/m08_lab
python labs/refund_cli.py reset
python labs/refund_cli.py submit --run-id r-small --customer cust-ada 'Please refund $24.99 for ORD-1001, it arrived broken'
python labs/refund_cli.py submit --run-id r-big --customer cust-ada 'Refund ORD-1002 please, wrong size'
python labs/refund_cli.py submit --run-id r-edge --customer cust-ada 'I want a refund for ORD-1003'
python labs/refund_cli.py pending
```

```text
data dir: /tmp/m08_lab/refunds
  ORD-1001  cust-ada      $24.99  delivered
  ORD-1002  cust-ada     $189.00  delivered
  ORD-1003  cust-ada      $50.00  delivered
  ORD-2001  cust-grace    $74.50  shipped
  ORD-2002  cust-grace    $30.00  cancelled
run_id:    r-small
status:    completed
decision:  auto_approved  -- amount below 5000 cents auto-approval limit
amount:    $24.99 on ORD-1001
payment:   pay_95c9b83839e88d02
email:     Your refund for ORD-1001 is on its way
head:      r-small:0006
run_id:    r-big
status:    interrupted  (AWAITING APPROVAL)
decision:  pending_human  -- amount >= 5000 cents requires human approval
amount:    $189.00 on ORD-1002
head:      r-big:0005
run_id:    r-edge
status:    interrupted  (AWAITING APPROVAL)
decision:  pending_human  -- amount >= 5000 cents requires human approval
amount:    $50.00 on ORD-1003
head:      r-edge:0005
2 run(s) awaiting approval
  r-edge: $50.00 on ORD-1003
  r-big: $189.00 on ORD-1002
```

Approve one and reject the other, from new processes:

```bash
python labs/refund_cli.py approve r-big --reviewer alice@support
python labs/refund_cli.py reject r-edge --reviewer alice@support --reason 'item was returned damaged by the customer'
python labs/refund_cli.py history r-big
```

```text
run_id:    r-big
status:    completed
decision:  human_approved  -- approved by alice@support
amount:    $189.00 on ORD-1002
payment:   pay_0918d4d6dfb7ab05
email:     Your refund for ORD-1002 is on its way
head:      r-big:0009
run_id:    r-edge
status:    completed
decision:  human_rejected  -- item was returned damaged by the customer
amount:    $50.00 on ORD-1003
email:     Update on your refund request for ORD-1003
head:      r-edge:0008
checkpoint    source     node             next             status       decision
r-big:0001    input      __start__        triage           pending      -
r-big:0002    loop       triage           lookup_order     pending      -
r-big:0003    loop       lookup_order     evaluate_policy  pending      -
r-big:0004    loop       evaluate_policy  human_approval   pending      pending_human
r-big:0005    interrupt  human_approval   human_approval   interrupted  pending_human
r-big:0006    update     __update__       human_approval   interrupted  pending_human
r-big:0007    loop       human_approval   execute_payment  pending      human_approved
r-big:0008    loop       execute_payment  notify           pending      human_approved
r-big:0009    loop       notify           -                completed    human_approved
```

Time-travel from `r-big:0007` (just before the payment) and check the ledger:

```bash
python labs/refund_cli.py replay r-big r-big:0007
python labs/refund_cli.py ledger
python labs/refund_cli.py approve r-big --reviewer bob
```

```text
run_id:    r-big
status:    completed
decision:  human_approved  -- approved by alice@support
amount:    $189.00 on ORD-1002
payment:   pay_0918d4d6dfb7ab05
email:     Your refund for ORD-1002 is on its way
head:      r-big:0012
  ORD-1001: refunds issued=1 total=$24.99 order.refunded=$24.99
  ORD-1002: refunds issued=1 total=$189.00 order.refunded=$189.00
  ORD-1003: refunds issued=0 total=$0.00 order.refunded=$0.00
  ORD-2001: refunds issued=0 total=$0.00 order.refunded=$0.00
  ORD-2002: refunds issued=0 total=$0.00 order.refunded=$0.00
error: RunNotResumableError: run 'r-big' already completed (decision=human_approved)
```

The replay produced the same `payment_id`, the ledger still shows exactly one refund per order, and a late second approval exits with status 2.

**Going to production from here:** swap SQLite for Postgres (same table shapes, `SELECT ... FOR UPDATE` or a conditional insert for the head check). Run the outbox relay as its own worker. Publish an "approval needed" event from the interrupt. Add an approval-expiry sweeper. Put the threshold and auto-approval kill switch in configuration. Alert on `failed` heads. The graph code doesn't change. That's the payoff of keeping control flow, state and side effects separate.
