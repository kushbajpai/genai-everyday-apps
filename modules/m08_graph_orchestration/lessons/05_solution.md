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

```python
class TriageResult(BaseModel):
    """Structured output of the triage classifier (LLM or fake)."""

    model_config = ConfigDict(extra="forbid")

    intent: Intent
    order_id: str | None = Field(default=None, description="Order id like 'ORD-1001' if the customer gave one")
    requested_amount_cents: int | None = Field(
        default=None, ge=0, description="Refund amount the customer asked for, in cents; null = full refund"
    )
    reason: str = Field(description="One-sentence justification of the classification")
    confidence: float = Field(ge=0.0, le=1.0)
```

`TriageResult` is the LLM's output contract. `extra="forbid"` becomes `additionalProperties: false` in the JSON schema that `messages.parse` sends. The `Field(description=...)` text goes to the model as well, so it doubles as prompt documentation. `requested_amount_cents: int | None` lets `None` mean "full refund", which is a different business case from "zero".

```python
class Decision(StrEnum):
    AUTO_APPROVED = "auto_approved"
    PENDING_HUMAN = "pending_human"
    HUMAN_APPROVED = "human_approved"
    HUMAN_REJECTED = "human_rejected"
    DENIED = "denied"  # policy says no (exceeds refundable balance, cancelled order, ...)
    NOT_APPLICABLE = "not_applicable"  # not a refund, order not found, etc.


APPROVED_DECISIONS = frozenset({Decision.AUTO_APPROVED, Decision.HUMAN_APPROVED})


class RefundState(TypedDict, total=False):
    """Graph state. Each key is a channel; un-annotated channels use last-write-wins."""

    customer_id: str
    message: str
    triage: dict[str, Any]
    order: dict[str, Any] | None
    order_history: list[dict[str, Any]]
    refund_amount_cents: int
    decision: str
    decision_reason: str
    approval: dict[str, Any] | None
    payment: dict[str, Any] | None
    payment_error: str | None
    notification: dict[str, Any] | None
    audit_log: Annotated[list[dict[str, Any]], append_list]
    errors: Annotated[list[str], append_list]
```

Design notes:

- `Decision` is a `StrEnum`, so its values serialize into checkpoints as plain strings and compare equal to them (`"auto_approved" == Decision.AUTO_APPROVED`).
- `APPROVED_DECISIONS` is the *single* definition of "money may move". The payment node checks it.
- Only `audit_log` and `errors` have reducers. Every other channel has exactly one owning node, and last-write-wins is the honest semantics for it.
- Domain objects are stored as dicts (`model_dump(mode="json")`) and re-validated where they're consumed (`Order.model_validate(state["order"])`). The state stays JSON, and the business logic still works with typed objects.

## Triage and Order Lookup Nodes

```python
def make_triage_node(tools: RefundTools) -> Callable[[RefundState], dict[str, Any]]:
    def triage(state: RefundState) -> dict[str, Any]:
        try:
            result = tools.classifier.classify(state["message"])
        except LLMError as exc:
            # Non-transient model failure (refusal, invalid output): escalate to a human
            # agent instead of crashing the run. Transient errors propagate to RetryPolicy.
            logger.warning("triage failed: %s", exc)
            fallback = TriageResult(intent=Intent.OTHER, reason=f"classifier_failed: {exc}", confidence=0.0)
            return {
                "triage": fallback.model_dump(mode="json"),
                "decision": Decision.NOT_APPLICABLE.value,
                "errors": [f"triage: {exc}"],
                "audit_log": _audit("triage", "classifier_failed"),
            }
        return {
            "triage": result.model_dump(mode="json"),
            "audit_log": _audit("triage", "classified", intent=result.intent.value, order_id=result.order_id),
        }

    return triage
```

The node distinguishes two failure classes. **Transient** LLM errors (rate limit, timeout, 5xx) propagate, and the node's `RetryPolicy(max_attempts=3, initial_backoff_s=0.2)` retries them. **Permanent** errors (refusal, invalid output) are *handled*. The run falls back to `intent=other`, records the error, and the customer is told a human will reply. Crashing the run on a refusal would leave the customer with no answer.

```python
def route_after_triage(state: RefundState) -> str:
    triage = state["triage"]
    if triage["intent"] == Intent.OTHER:
        return "respond"
    if not triage.get("order_id"):
        return "respond"
    return "lookup"


def make_lookup_node(tools: RefundTools) -> Callable[[RefundState], dict[str, Any]]:
    def lookup_order(state: RefundState) -> dict[str, Any]:
        order_id = state["triage"]["order_id"]
        order = tools.orders.get_order(order_id)
        history = tools.orders.list_orders(state["customer_id"])
        # Authorization: never reveal or refund an order that belongs to someone else.
        # "Not yours" and "doesn't exist" are deliberately indistinguishable.
        if order is None or order.customer_id != state["customer_id"]:
            return {
                "order": None,
                "order_history": [o.model_dump(mode="json") for o in history],
                "decision": Decision.NOT_APPLICABLE.value,
                "decision_reason": "order_not_found",
                "audit_log": _audit("lookup_order", "not_found", order_id=order_id),
            }
        return {
            "order": order.model_dump(mode="json"),
            "order_history": [o.model_dump(mode="json") for o in history],
            "audit_log": _audit("lookup_order", "found", order_id=order_id, status=order.status),
        }

    return lookup_order


def route_after_lookup(state: RefundState) -> str:
    if state.get("order") is None:
        return "respond"
    if state["triage"]["intent"] == Intent.ORDER_STATUS:
        return "respond"
    return "evaluate"
```

Authorization lives in the lookup node: an order that exists but belongs to another customer gets *exactly* the "not found" treatment. Saying "that order isn't yours" confirms the order id exists, which is an enumeration leak. The order history is loaded for the policy and for a human reviewer's context, even though the reference policy doesn't use it.

## Policy Evaluation and the Approval Gate

```python
def make_policy_node(threshold_cents: int) -> Callable[[RefundState], dict[str, Any]]:
    def evaluate_policy(state: RefundState) -> dict[str, Any]:
        order = Order.model_validate(state["order"])
        requested = state["triage"].get("requested_amount_cents")
        amount = order.refundable_cents if requested is None else requested

        def deny(reason: str) -> dict[str, Any]:
            return {
                "refund_amount_cents": amount,
                "decision": Decision.DENIED.value,
                "decision_reason": reason,
                "audit_log": _audit("evaluate_policy", "denied", reason=reason, amount_cents=amount),
            }

        if order.status == "cancelled":
            return deny("order was cancelled and never charged")
        if amount <= 0:
            return deny("nothing left to refund on this order")
        if amount > order.refundable_cents:
            return deny(f"requested amount exceeds refundable balance of {order.refundable_cents} cents")
        if amount < threshold_cents:
            decision, reason = Decision.AUTO_APPROVED, f"amount below {threshold_cents} cents auto-approval limit"
        else:
            decision, reason = Decision.PENDING_HUMAN, f"amount >= {threshold_cents} cents requires human approval"
        return {
            "refund_amount_cents": amount,
            "decision": decision.value,
            "decision_reason": reason,
            "audit_log": _audit("evaluate_policy", decision.value, amount_cents=amount),
        }

    return evaluate_policy
```

The threshold check is `amount < threshold_cents`, so **exactly $50.00 (5000 cents) goes to a human**. That boundary is the spec's most likely off-by-one, and it has its own test. The policy node is pure: no I/O, no retries, and fully unit-testable. The threshold is a constructor argument, so a policy change is configuration, not code.

```python
def route_after_policy(state: RefundState) -> str:
    return {
        Decision.AUTO_APPROVED: "pay",
        Decision.PENDING_HUMAN: "needs_human",
    }.get(Decision(state["decision"]), "respond")


def human_approval(state: RefundState) -> dict[str, Any]:
    """The approval gate. The engine halts *before* this node (interrupt_before).

    By the time it runs, an operator has written ``approval`` into state via
    ``CustomerRefundGraph.approve/reject``. If someone resumed the run without a
    decision, we re-interrupt dynamically rather than guess.
    """
    approval = state.get("approval")
    if not approval:
        raise NodeInterrupt("resumed without an approval decision", {"run_requires": "approval"})
    if approval["approved"]:
        return {
            "decision": Decision.HUMAN_APPROVED.value,
            "decision_reason": f"approved by {approval['reviewer']}",
            "audit_log": _audit(HUMAN_GATE, "approved", reviewer=approval["reviewer"]),
        }
    return {
        "decision": Decision.HUMAN_REJECTED.value,
        "decision_reason": approval.get("note") or "rejected by reviewer",
        "audit_log": _audit(HUMAN_GATE, "rejected", reviewer=approval["reviewer"]),
    }


def route_after_approval(state: RefundState) -> str:
    return "pay" if state["decision"] == Decision.HUMAN_APPROVED else "respond"
```

`human_approval` is wired with `interrupt_before=[HUMAN_GATE]`, so the engine halts *before* it. By the time the node runs, `approve()`/`reject()` has written `approval` into state. The node's only job is to turn that decision into `decision` + `audit_log`. If someone calls `graph.resume()` directly without writing a decision, the node raises `NodeInterrupt` and the run re-parks at the gate instead of defaulting to approve or reject (`test_resume_without_decision_reinterrupts`).

## Payment Execution and Idempotency

```python
def make_payment_node(tools: RefundTools) -> Callable[[RefundState, RunContext], dict[str, Any]]:
    def execute_payment(state: RefundState, ctx: RunContext) -> dict[str, Any]:
        # Defence in depth: the router already checked, but a bad update_state()
        # must never be able to move money.
        if Decision(state["decision"]) not in APPROVED_DECISIONS:
            raise PermissionError(f"payment attempted with decision={state['decision']!r}")
        order = Order.model_validate(state["order"])
        key = refund_idempotency_key(ctx.thread_id, order.order_id)
        try:
            receipt = tools.gateway.refund(
                order_id=order.order_id,
                amount_cents=state["refund_amount_cents"],
                currency=order.currency,
                idempotency_key=key,
            )
        except PaymentDeclinedError as exc:
            return {
                "payment": None,
                "payment_error": str(exc),
                "errors": [f"payment: {exc}"],
                "audit_log": _audit("execute_payment", "declined", error=str(exc)),
            }
        tools.orders.record_refund(
            order_id=order.order_id, payment_id=receipt.payment_id, amount_cents=receipt.amount_cents
        )
        return {
            "payment": receipt.model_dump(mode="json"),
            "payment_error": None,
            "audit_log": _audit(
                "execute_payment", "refunded", payment_id=receipt.payment_id, replayed=receipt.replayed
            ),
        }

    return execute_payment
```

Three layers of protection surround the only node that moves money:

1. **Precondition guard.** It raises `PermissionError` unless the decision is approved, whatever the router did. `test_payment_node_refuses_unapproved_decision` uses `update_state(..., as_node=...)` to force a run onto the payment node with a `denied` decision and asserts that no refund is issued.
2. **Idempotency key** from `ctx.thread_id` (the run id) and the order id. It's stable across retry, resume and replay.
3. **Idempotent ledger update.** `record_refund` does `INSERT OR IGNORE` into `applied_refunds` keyed by `payment_id`, in the same transaction as `refunded_cents += amount`.

A permanent decline (`PaymentDeclinedError`) is *handled*, routing to `notify` with a "payment failed" message. A transient error propagates to the retry policy.

The gateway side, with processor semantics modeled on Stripe-style idempotency:

```python
def refund_idempotency_key(run_id: str, order_id: str) -> str:
    """One refund per (run, order). Stable across resumes, retries and replays."""
    return f"refund:{run_id}:{order_id}"
```

```python
    def refund(self, *, order_id: str, amount_cents: int, currency: str, idempotency_key: str) -> PaymentReceipt: ...


def refund_idempotency_key(run_id: str, order_id: str) -> str:
    """One refund per (run, order). Stable across resumes, retries and replays."""
    return f"refund:{run_id}:{order_id}"


_DDL = """
CREATE TABLE IF NOT EXISTS refunds (
    idempotency_key TEXT PRIMARY KEY,
    payment_id      TEXT NOT NULL UNIQUE,
    order_id        TEXT NOT NULL,
    amount_cents    INTEGER NOT NULL CHECK (amount_cents > 0),
    currency        TEXT NOT NULL,
    request_hash    TEXT NOT NULL,
    created_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
"""


class SqliteLedgerGateway:
    """A local stand-in for a payment processor that persists a refund ledger.

    It implements the processor-side semantics you rely on in production:
    same key + same request -> cached result (no new money movement);
    same key + different request -> ``IdempotencyConflictError``.
    """

    def __init__(self, path: str | Path, *, declined_orders: frozenset[str] = frozenset()) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._declined = declined_orders
        self._lock = threading.Lock()
        try:
            self._conn = sqlite3.connect(self.path, timeout=30, isolation_level=None, check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(_DDL)
        except sqlite3.Error as exc:
            raise TransientPaymentError(f"payment ledger unavailable: {exc}") from exc

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def refund(self, *, order_id: str, amount_cents: int, currency: str, idempotency_key: str) -> PaymentReceipt:
        if amount_cents <= 0:
            raise PaymentDeclinedError(f"refund amount must be positive, got {amount_cents}")
        request_hash = hashlib.sha256(
            json.dumps([order_id, amount_cents, currency], separators=(",", ":")).encode()
        ).hexdigest()
        payment_id = "pay_" + hashlib.sha256(idempotency_key.encode()).hexdigest()[:16]
        with self._lock:
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                row = self._conn.execute(
                    "SELECT * FROM refunds WHERE idempotency_key = ?", (idempotency_key,)
                ).fetchone()
                if row is not None:
                    self._conn.execute("COMMIT")
                    if row["request_hash"] != request_hash:
                        raise IdempotencyConflictError(
                            f"key {idempotency_key!r} reused with different parameters "
                            f"(stored {row['order_id']}/{row['amount_cents']}, got {order_id}/{amount_cents})"
                        )
                    logger.info("idempotent replay key=%s payment=%s", idempotency_key, row["payment_id"])
                    return PaymentReceipt(
                        payment_id=row["payment_id"],
                        idempotency_key=idempotency_key,
                        order_id=row["order_id"],
                        amount_cents=row["amount_cents"],
                        currency=row["currency"],
                        status="succeeded",
                        replayed=True,
                    )
                if order_id in self._declined:
                    self._conn.execute("ROLLBACK")
                    raise PaymentDeclinedError(f"processor declined refund for {order_id}")
                self._conn.execute(
                    """INSERT INTO refunds (idempotency_key, payment_id, order_id, amount_cents, currency, request_hash)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (idempotency_key, payment_id, order_id, amount_cents, currency, request_hash),
                )
                self._conn.execute("COMMIT")
            except sqlite3.Error as exc:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise TransientPaymentError(f"ledger write failed: {exc}") from exc
        logger.info("refund issued key=%s payment=%s amount=%d", idempotency_key, payment_id, amount_cents)
        return PaymentReceipt(
            payment_id=payment_id,
            idempotency_key=idempotency_key,
            order_id=order_id,
            amount_cents=amount_cents,
            currency=currency,
            status="succeeded",
        )
```

The request fingerprint (`sha256` of order, amount and currency) lets the gateway tell a *retry* (same key, same request, so return the cached receipt) from a *bug* (same key, different request, so `IdempotencyConflictError`). The `payment_id` is derived from the key, which keeps lab output deterministic. A real processor assigns its own. `BEGIN IMMEDIATE` makes "check key, then insert" atomic across processes.

## Notification Generation and the Outbox

```python
def _notification_facts(state: RefundState) -> dict[str, Any]:
    triage = state.get("triage", {})
    order = state.get("order") or {}
    decision = state.get("decision")
    facts: dict[str, Any] = {"order_id": triage.get("order_id"), "amount_cents": state.get("refund_amount_cents")}
    if state.get("payment"):
        facts |= {"outcome": "refunded", "payment_id": state["payment"]["payment_id"]}
    elif state.get("payment_error"):
        facts |= {"outcome": "payment_failed"}
    elif decision in (Decision.HUMAN_REJECTED, Decision.DENIED):
        facts |= {"outcome": decision, "reason": state.get("decision_reason", "")}
    elif triage.get("intent") == Intent.ORDER_STATUS and order:
        facts |= {"outcome": "order_status", "order_status": order.get("status")}
    elif state.get("decision_reason") == "order_not_found":
        facts |= {"outcome": "order_not_found"}
    elif triage.get("intent") == Intent.REFUND_REQUEST and not triage.get("order_id"):
        facts |= {"outcome": "need_order_id"}
    else:
        facts |= {"outcome": "acknowledged"}
    return facts


def make_notify_node(tools: RefundTools) -> Callable[[RefundState, RunContext], dict[str, Any]]:
    def notify(state: RefundState, ctx: RunContext) -> dict[str, Any]:
        facts = _notification_facts(state)
        note = tools.notifier.generate(facts)
        queued = None
        if tools.outbox is not None:
            queued = tools.outbox.enqueue(
                dedupe_key=f"{ctx.thread_id}:{facts['outcome']}",
                customer_id=state["customer_id"],
                notification=note,
            )
        update: dict[str, Any] = {
            "notification": note.model_dump(mode="json"),
            "audit_log": _audit("notify", "queued" if queued is not False else "deduplicated", outcome=facts["outcome"]),
        }
        if "decision" not in state:
            update["decision"] = Decision.NOT_APPLICABLE.value
        return update

    return notify
```

The notifier receives **facts** computed from state, never the raw conversation. The outcome precedence (payment → payment error → rejection/denial → status → not found → missing id → acknowledged) is deterministic and covers every terminal path in the graph. The outbox dedupe key is `run_id:outcome`. A replay that ends in the same outcome doesn't send a second email, and a replay that legitimately changes the outcome (a correction) does.

The LLM variant writes friendlier copy but has to *prove* it kept the facts:

```python
class LLMNotificationGenerator:
    """LLM-drafted wording with fact verification and a deterministic fallback."""

    def __init__(self, llm: StructuredLLM, fallback: NotificationGenerator | None = None) -> None:
        self._llm = llm
        self._fallback = fallback or TemplateNotificationGenerator()

    def generate(self, facts: dict[str, Any]) -> Notification:
        try:
            draft = self._llm.parse(
                system=NOTIFY_SYSTEM_PROMPT,
                user=f"<facts>{json.dumps(facts, sort_keys=True)}</facts>",
                schema=Notification,
                max_tokens=600,
            )
        except LLMError as exc:
            logger.warning("notification LLM failed (%s); using template", exc)
            return self._fallback.generate(facts)
        required = [str(facts["order_id"])] if facts.get("order_id") else []
        if facts.get("amount_cents") and facts.get("outcome") == "refunded":
            required.append(format_usd(facts["amount_cents"]))
        missing = [r for r in required if r not in draft.body]
        if missing:
            logger.warning("LLM draft dropped facts %s; using template", missing)
            return self._fallback.generate(facts)
        return draft
```

If the draft omits the exact order id or the exact amount string, the template is used instead. Models paraphrase "$189.00" into "your refund", and a customer email without the amount generates a support ticket.

```python
    def enqueue(self, *, dedupe_key: str, customer_id: str, notification: Notification) -> bool:
        """Queue a message; returns False if this dedupe key was already queued."""
        with self._lock:
            try:
                cur = self._conn.execute(
                    "INSERT OR IGNORE INTO outbox (dedupe_key, customer_id, subject, body) VALUES (?, ?, ?, ?)",
                    (dedupe_key, customer_id, notification.subject, notification.body),
                )
            except sqlite3.Error as exc:
                raise OutboxError(f"enqueue failed: {exc}") from exc
        return cur.rowcount == 1
```

## The CustomerRefundGraph Facade

```python
class CustomerRefundGraph:
    """Service facade: submit refund requests, list/approve/reject paused runs, time-travel.

    All durable state lives in the checkpointer + tools, so any process can
    construct a new instance and pick up a paused run by its ``run_id``.
    """

    def __init__(
        self,
        *,
        checkpointer: Checkpointer,
        tools: RefundTools,
        threshold_cents: int = APPROVAL_THRESHOLD_CENTS,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        self.tools = tools
        self.checkpointer = checkpointer
        self.threshold_cents = threshold_cents
        self.graph = build_refund_graph(tools, checkpointer=checkpointer, threshold_cents=threshold_cents, sleep=sleep)

    @classmethod
    def from_sqlite(
        cls,
        data_dir: str,
        *,
        classifier: TriageClassifier | None = None,
        notifier: NotificationGenerator | None = None,
        gateway: PaymentGateway | None = None,
        threshold_cents: int = APPROVAL_THRESHOLD_CENTS,
    ) -> CustomerRefundGraph:
        """Wire everything to SQLite files in ``data_dir`` (offline fakes for the LLM by default)."""
        tools = RefundTools(
            classifier=classifier or TriageClassifier(KeywordTriageLLM()),
            orders=SqliteOrderRepository(f"{data_dir}/orders.db"),
            gateway=gateway or SqliteLedgerGateway(f"{data_dir}/payments.db"),
            notifier=notifier or TemplateNotificationGenerator(),
            outbox=SqliteOutbox(f"{data_dir}/outbox.db"),
        )
        return cls(
            checkpointer=SqliteCheckpointer(f"{data_dir}/checkpoints.db"), tools=tools, threshold_cents=threshold_cents
        )

    # ---------------------------------------------------------------- API #
    def submit(self, *, customer_id: str, message: str, run_id: str | None = None) -> RefundOutcome:
        if not customer_id.strip() or not message.strip():
            raise ValueError("customer_id and message are required")
        result = self.graph.invoke(
            {"customer_id": customer_id, "message": message, "audit_log": _audit("api", "submitted")},
            thread_id=run_id,
        )
        return self._outcome(result)

    def approve(self, run_id: str, *, reviewer: str, note: str = "") -> RefundOutcome:
        return self._decide(run_id, approved=True, reviewer=reviewer, note=note)

    def reject(self, run_id: str, *, reviewer: str, reason: str) -> RefundOutcome:
        if not reason.strip():
            raise ValueError("a rejection reason is required (it is sent to the customer)")
        return self._decide(run_id, approved=False, reviewer=reviewer, note=reason)

    def status(self, run_id: str) -> RefundOutcome:
        return self._outcome(RunResult.from_checkpoint(self.graph.get_state(run_id)))

    def pending_approvals(self) -> list[RefundOutcome]:
        pending: list[RefundOutcome] = []
        for run_id in self.checkpointer.threads():
            head = self.checkpointer.get(run_id)
            if head is not None and self._is_awaiting_approval(head):
                pending.append(self._outcome(RunResult.from_checkpoint(head)))
        return pending

    def history(self, run_id: str) -> list[Checkpoint]:
        return self.graph.get_history(run_id)

    def replay(self, run_id: str, checkpoint_id: str) -> RefundOutcome:
        return self._outcome(self.graph.replay(run_id, checkpoint_id))

    # ----------------------------------------------------------- internals #
    @staticmethod
    def _is_awaiting_approval(head: Checkpoint) -> bool:
        return head.status is RunStatus.INTERRUPTED and head.next_node == HUMAN_GATE

    def _decide(self, run_id: str, *, approved: bool, reviewer: str, note: str) -> RefundOutcome:
        if not reviewer.strip():
            raise ValueError("reviewer identity is required for the audit trail")
        head = self.graph.get_state(run_id)
        if head.status is RunStatus.COMPLETED:
            raise RunNotResumableError(f"run {run_id!r} already completed (decision={head.values.get('decision')})")
        if not self._is_awaiting_approval(head):
            raise RunNotAwaitingApprovalError(f"run {run_id!r} is {head.status.value} at {head.next_node!r}")
        approval = {"approved": approved, "reviewer": reviewer, "note": note, "decided_at": _now()}
        logger.info("run=%s %s by %s", run_id, "approved" if approved else "rejected", reviewer)
        result = self.graph.resume(
            run_id,
            update={"approval": approval, "audit_log": _audit("api", "decision_recorded", reviewer=reviewer)},
        )
        return self._outcome(result)

    def _outcome(self, result: RunResult) -> RefundOutcome:
        v = result.values
        payment = v.get("payment") or {}
        note = v.get("notification")
        return RefundOutcome(
            run_id=result.thread_id,
            status=result.status.value,
            decision=v.get("decision"),
            decision_reason=v.get("decision_reason"),
            amount_cents=v.get("refund_amount_cents"),
            order_id=(v.get("triage") or {}).get("order_id"),
            payment_id=payment.get("payment_id"),
            notification=Notification.model_validate(note) if note else None,
            awaiting_approval=result.status is RunStatus.INTERRUPTED and result.next_node == HUMAN_GATE,
            checkpoint_id=result.checkpoint_id,
        )
```

API decisions:

- **`approve`/`reject` validate before resuming.** Completed → `RunNotResumableError`. Not parked at the gate → `RunNotAwaitingApprovalError`. An empty reviewer, or an empty rejection reason (it goes to the customer), → `ValueError`.
- **The decision and an audit entry are written in one `update_state` through reducers**, then the run resumes. Checkpoint `:0006` in the history is the human's signature.
- **Races are handled by the checkpointer, not the facade.** Two `approve` calls that both pass validation still serialize on the compare-and-swap head write, and the loser gets `ConcurrentUpdateError`.
- **`RefundOutcome` is derived from the head checkpoint**, so `status()` in any process gives the same answer as the call that produced it.
- **`from_sqlite`** wires offline fakes by default (`KeywordTriageLLM`, the template notifier). Production passes `TriageClassifier(AnthropicStructuredLLM())` and `LLMNotificationGenerator(...)`, as `labs/refund_cli.py --live` does.

## The Pytest Harness

`tests/test_refund_graph.py` covers every edge case from the assignment. Each test gets a fresh `tmp_path` world from the `refund_service` fixture, and `ANTHROPIC_API_KEY` is removed by an autouse fixture so nothing can reach the network. The suite runs in about 2 seconds.

The boundary test:

```python
def test_exactly_fifty_dollars_requires_human(refund_service: CustomerRefundGraph) -> None:
    out = refund_service.submit(customer_id="cust-ada", message="I want a refund for ORD-1003", run_id="b5000")
    assert out.amount_cents == 5_000
    assert out.status == "interrupted"
    assert out.awaiting_approval is True
    assert out.decision == Decision.PENDING_HUMAN
    assert _gateway(refund_service).refund_count() == 0
```

Interrupt in one instance, resume in another. Two `CustomerRefundGraph.from_sqlite` instances share nothing but the files on disk:

```python
def test_large_refund_pauses_then_resumes_in_new_engine_instance(data_dir: Path) -> None:
    svc_a = CustomerRefundGraph.from_sqlite(str(data_dir))
    svc_a.tools.orders.seed()
    paused = svc_a.submit(customer_id="cust-ada", message="Refund ORD-1002 please, wrong size", run_id="big")
    assert paused.awaiting_approval
    assert [p.run_id for p in svc_a.pending_approvals()] == ["big"]
    assert _gateway(svc_a).refund_count() == 0

    # A completely separate instance (new connections, new compiled graph) -- what a
    # different process / API worker would have.
    svc_b = CustomerRefundGraph.from_sqlite(str(data_dir))
    done = svc_b.approve("big", reviewer="alice@support", note="customer is VIP")
    assert done.status == "completed"
    assert done.decision == Decision.HUMAN_APPROVED
    assert done.payment_id is not None
    assert _gateway(svc_b).refund_count("ORD-1002") == 1
    assert svc_b.pending_approvals() == []
    head = svc_b.history("big")[0]
    assert head.values["approval"]["reviewer"] == "alice@support"
    events = [e["event"] for e in head.values["audit_log"]]
    assert events.index("decision_recorded") < events.index("approved") < events.index("refunded")

    with pytest.raises(RunNotResumableError):
        svc_b.approve("big", reviewer="bob")
```

Time travel cannot double-charge:

```python
def test_replay_from_before_payment_does_not_double_charge(refund_service: CustomerRefundGraph) -> None:
    refund_service.submit(customer_id="cust-ada", message="refund ORD-1002", run_id="tt")
    first = refund_service.approve("tt", reviewer="alice")
    before_payment = next(cp for cp in refund_service.history("tt") if cp.next_node == "execute_payment")

    replayed = refund_service.replay("tt", before_payment.checkpoint_id)
    assert replayed.status == "completed"
    assert replayed.payment_id == first.payment_id  # same idempotency key -> same payment
    head = refund_service.history("tt")[0]
    assert head.values["payment"]["replayed"] is True
    gw = _gateway(refund_service)
    assert gw.refund_count("ORD-1002") == 1
    assert gw.total_refunded("ORD-1002") == 18_900
    assert refund_service.tools.orders.get_order("ORD-1002").refunded_cents == 18_900
    assert refund_service.tools.outbox.count("cust-ada") == 1  # notification deduplicated too
```

The lost-response failure injection, the classic double-charge trap:

```python
class CommitThenTimeoutGateway:
    """Money moves, then the response is lost -- the classic double-charge trap."""

    def __init__(self, inner: SqliteLedgerGateway) -> None:
        self.inner = inner
        self.calls = 0

    def refund(self, *, order_id: str, amount_cents: int, currency: str, idempotency_key: str) -> PaymentReceipt:
        self.calls += 1
        receipt = self.inner.refund(
            order_id=order_id, amount_cents=amount_cents, currency=currency, idempotency_key=idempotency_key
        )
        if self.calls == 1:
            raise TransientPaymentError("read timeout after request was sent")
        return receipt


def test_retry_after_lost_response_is_safe(data_dir: Path) -> None:
    ledger = SqliteLedgerGateway(data_dir / "payments.db")
    flaky = CommitThenTimeoutGateway(ledger)
    svc = CustomerRefundGraph.from_sqlite(str(data_dir), gateway=flaky)
    svc.graph.sleep = lambda _s: None
    svc.tools.orders.seed()
    out = svc.submit(customer_id="cust-ada", message="refund $20 for ORD-1001", run_id="lost")
    assert out.status == "completed"
    assert flaky.calls == 2
    assert ledger.refund_count() == 1
    assert svc.tools.orders.get_order("ORD-1001").refunded_cents == 2_000
```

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
