# Assignment: The Autonomous CustomerRefundGraph

You're the AI engineer on a support-automation team. Right now, human agents handle every refund ticket by hand. Leadership wants an agent that resolves small refunds on its own and routes large ones to a human, without ever double-charging the company and without losing a request when a deploy restarts the workers. Build it.

## Problem Statement

Implement `CustomerRefundGraph`, a checkpointed, cyclical-capable state machine that takes a customer's free-text message and drives it to one of these outcomes: refunded, denied by policy, rejected by a human, payment failed, or a non-refund response. The graph has five work nodes plus an approval gate:

```text
 [1 triage] -> [2 lookup_order] -> [3 evaluate_policy] --< $50--> [4 execute_payment] -> [5 notify] -> END
      |               |                    |                              ^                ^
      |               |                    +-- >= $50 --> ((human_approval)) --approved--+  |
      |               |                    +-- denied ------------------------------------>+
      |               +-- not found / status only ---------------------------------------->+
      +-- other intent / no order id / classifier failure --------------------------------->+
```

1. **Triage and intent analysis.** An LLM classifier (`claude-opus-5-5` with structured outputs, behind a `Protocol`) labels the intent (`refund_request`, `order_status`, `other`) and extracts `order_id` and the requested amount.
2. **Database lookup.** Load the order and the customer's order history from a persistent store.
3. **Policy evaluation.** Refunds **under $50.00 are auto-approved**. Refunds of **$50.00 or more pause the graph for human approval.** Requests that exceed the refundable balance, or target cancelled orders, are denied.
4. **Payment gateway execution.** Issue the refund through a gateway tool with an idempotency key.
5. **Confirmation notification.** Generate the customer-facing message for every terminal outcome and queue it for delivery.

The approval gate must persist the run and *return*. Approval arrives later, possibly days later and in a different process, through an explicit API.

## Functional Requirements

**FR1 — Typed state.** Define the state as a `TypedDict` (or Pydantic model) with explicit channels. Logs and errors must use an **append reducer**. Every other channel uses last-write-wins. Money is stored in integer cents.

**FR2 — Triage via structured output.** The triage node calls a `StructuredLLM`-style protocol that returns a validated Pydantic `TriageResult`. Provide (a) a real implementation using `anthropic` `messages.parse(..., output_format=TriageResult)` with model `claude-opus-5-5`, and (b) a deterministic offline fake used by the tests. Don't send `temperature`/`top_p`/`top_k`, which this model rejects.

**FR3 — Routing on classifications.** Use conditional edges with explicit path maps:
- `other`, or no order id → `notify`
- order not found, or not owned by the requester → `notify` (the two cases must be indistinguishable to the customer)
- `order_status` → `notify` with the order's status
- `refund_request` → `evaluate_policy`

**FR4 — Policy.** `amount = requested_amount or refundable_balance`. Deny if the order is cancelled, if `amount <= 0`, or if `amount > refundable_balance`. Auto-approve if `amount < 5000` cents. Otherwise set `pending_human` and route to the approval gate. **Exactly $50.00 requires a human.**

**FR5 — Approval gate.** The gate node is configured as `interrupt_before`. When reached, the run is persisted with status `interrupted` and the call returns. Expose:
- `submit(customer_id, message, run_id=None) -> RefundOutcome`
- `approve(run_id, reviewer, note="") -> RefundOutcome`
- `reject(run_id, reviewer, reason) -> RefundOutcome`
- `status(run_id) -> RefundOutcome`
- `pending_approvals() -> list[RefundOutcome]`
- `history(run_id)` and `replay(run_id, checkpoint_id)` for time travel

`approve`/`reject` must work from a **brand-new instance** (new process, new connections) using only the persisted state.

**FR6 — Persistence.** Write a checkpoint to SQLite after **every** step: the run id, a monotonic sequence, the parent pointer, the full state, the next node and the status. The head checkpoint is the run's source of truth.

**FR7 — Idempotent payment.** The payment node passes an idempotency key derived from the run id and order id. The gateway must return the original receipt for a repeated key with identical parameters, and raise on a reused key with different parameters. Resume, retry and replay must never move money twice. The order's `refunded_cents` must also be updated exactly once.

**FR8 — Notification.** Every terminal path produces a notification (subject + body) from facts in state: amount, order id, payment reference and reason. Queue it in an outbox with a dedupe key, so a replayed run doesn't email the customer twice.

**FR9 — Audit trail.** Every node appends an audit entry. The human decision (reviewer, note, timestamp) is stored in state and visible in the history.

## Constraints

- **Python 3.13**, full type hints, `logging` (no `print` in library code), Pydantic v2 for domain models.
- **No network in tests.** `pytest` must pass with no `ANTHROPIC_API_KEY` set. Inject the LLM, repository and gateway through protocols or constructor arguments, not globals.
- **SQLite checkpointer** (standard library `sqlite3`). The graph engine may be your own (recommended: extend the engine from lessons 2-3) or LangGraph with a SQLite saver. If you use LangGraph, keep it out of the test-critical path or pin it in `requirements.txt`.
- **Routers are pure.** No I/O and no LLM calls in routing functions.
- **Bounded execution.** Configure a step limit, and route every failure path to a terminal state.
- **Security.**
  - The payment node must refuse to run unless the decision is `auto_approved` or `human_approved`, even if state was edited.
  - A crash must not bypass the approval gate. Resuming a `pending` head that points at the gate must halt again.
  - Approving a completed run, or a run not parked at the gate, must raise a specific exception.
  - Customer text is untrusted: delimit it in the prompt, and discard any extracted `order_id` that doesn't appear in the message.

## Edge Cases You Must Handle

| # | Scenario | Required behavior |
|---|---|---|
| 1 | Refund of $49.99 | auto-approved, paid, notified; no interrupt |
| 2 | Refund of exactly $50.00 | `interrupted` at the gate; nothing paid |
| 3 | Full refund of a $189.00 order | interrupt → `approve` from a **new instance** → paid once |
| 4 | Reviewer rejects | no payment; customer notified with the reason; run `completed` |
| 5 | `approve` called twice | second call raises; still one payment |
| 6 | Two approvers race | exactly one resume succeeds (compare-and-swap on the checkpoint head) |
| 7 | Replay from the checkpoint before `execute_payment` | same `payment_id`, `replayed=True`, ledger count 1, one outbox message |
| 8 | Replay a fully refunded run from the start | policy re-reads the order and **denies** (nothing left to refund); no new charge |
| 9 | Gateway commits but the response times out (lost response) | retry with the same key returns the cached receipt; one refund |
| 10 | Gateway declines permanently | route to `notify` with a "payment failed" message; no retry storm |
| 11 | Requested amount exceeds the refundable balance | denied with the reason |
| 12 | Cancelled order | denied |
| 13 | Order belongs to a different customer | same response as "not found" |
| 14 | Message with no order id | ask for the order number; no lookup |
| 15 | LLM refuses / returns invalid output | fall back to `other` and notify; error recorded in `errors` |
| 16 | LLM invents an order id not in the message | discarded by the guardrail |
| 17 | Resume without a decision in state | gate re-interrupts (dynamic interrupt); never guesses |

## Deliverables and Starter Interfaces

Deliver:

1. A package (for example `src/<your_pkg>/refund/`) with the graph, nodes, routers, models, repository, gateway, notifier and outbox.
2. A SQLite-backed checkpointer, or your reuse of the module's engine.
3. A pytest suite covering at least edge cases 1-9, 15 and 17.
4. A CLI or script that demonstrates submit → pending → approve in **separate invocations**.
5. A short `DESIGN.md` section in your PR description: state schema, graph diagram, idempotency strategy and failure modes.

Starter protocols (you may extend them):

```python
from typing import Protocol

class TriageLLM(Protocol):
    def parse(self, *, system: str, user: str, schema: type[TriageResult], max_tokens: int = 1024) -> TriageResult: ...

class OrderRepository(Protocol):
    def get_order(self, order_id: str) -> Order | None: ...
    def list_orders(self, customer_id: str, *, limit: int = 20) -> list[Order]: ...
    def record_refund(self, *, order_id: str, payment_id: str, amount_cents: int) -> bool: ...

class PaymentGateway(Protocol):
    def refund(self, *, order_id: str, amount_cents: int, currency: str, idempotency_key: str) -> PaymentReceipt: ...
```

Seed data you can use (cents):

| order_id | customer | total | status |
|---|---|---|---|
| ORD-1001 | cust-ada | 2,499 | delivered |
| ORD-1002 | cust-ada | 18,900 | delivered |
| ORD-1003 | cust-ada | 5,000 | delivered |
| ORD-2001 | cust-grace | 7,450 | shipped |
| ORD-2002 | cust-grace | 3,000 | cancelled |

Sample inputs:

```text
cust-ada:   "Please refund $24.99 for ORD-1001, it arrived broken"      -> auto_approved, $24.99
cust-ada:   "I want a refund for ORD-1003"                               -> pending_human, $50.00
cust-ada:   "Refund ORD-1002 please, wrong size"                         -> pending_human, $189.00
cust-grace: "refund ORD-1002"                                            -> not found (not her order)
cust-grace: "Where is ORD-2001?"                                         -> status: shipped
cust-ada:   "refund $30 on ORD-1001"                                     -> denied (exceeds $24.99)
```

## Rubric

| Criterion | Pass | Good | Production-Ready |
|---|---|---|---|
| **Graph design** | 5 nodes wired; <$50 auto, ≥$50 pauses | Conditional edges with explicit path maps; every failure path reaches `notify`; step limit | Compile-time topology validation (dead ends, unreachable nodes, unknown gate names); routers pure and unit-tested |
| **State schema** | TypedDict with the needed keys | Append reducers for audit/errors; integer cents; JSON-only values | Unknown-channel and non-JSON updates rejected at the producing node; nodes get copies (no history mutation) |
| **LLM triage** | Classifier returns an intent | Structured outputs (`messages.parse`) with Pydantic; offline fake; no sampling params | `stop_reason` handling (refusal/max_tokens), transient-vs-permanent error mapping to retries, hallucinated-id guardrail, low-confidence downgrade, prompt delimiting |
| **Persistence** | State saved at the interrupt | Checkpoint per step in SQLite; resume in a new instance | Compare-and-swap head writes (race-safe), WAL, schema version, full history with sources (input/loop/interrupt/update/fork/error) |
| **HITL** | `approve()` resumes the run | `reject()` path; reviewer identity + timestamp recorded; `pending_approvals()` | Gate cannot be bypassed by crash or replay; approving completed/non-gated runs raises specific errors; dynamic re-interrupt when no decision |
| **Payments** | Refund is issued | Idempotency key from the run id; no double charge on resume | Processor-side semantics (cached receipt, conflict on param mismatch); lost-response retry safe; ledger update deduped; payment node guards its own preconditions |
| **Time travel** | History can be listed | Replay from a checkpoint re-executes | Replay forks without altering the original branch; replay before payment is provably single-charge; replay re-reads world state (documented) |
| **Tests** | Auto path and approval path tested | ≥ 12 tests incl. $50 boundary, rejection, new-instance resume | All 17 edge cases; tests run offline in < 5 s; failure injection (lost response, decline, refusal) |
| **Operability** | Script demonstrates the flow | Separate-process CLI (submit/approve/status) | Structured logging, cost logging for LLM calls, deterministic run/checkpoint ids, clear operator error messages and exit codes |
