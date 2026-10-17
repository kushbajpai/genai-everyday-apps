"""CustomerRefundGraph: triage -> lookup -> policy -> (human gate) -> payment -> notify.

```text
            START
              |
          [triage] --(other / no order id / classifier failed)----------+
              | refund_request | order_status                         |
              v                                                       |
        [lookup_order] --(not found / status only)-------------------+
              | refund                                                |
              v                                                       |
       [evaluate_policy] --(denied)----------------------------------+
         |            |                                               |
  < $50  |            | >= $50                                        |
 (auto)  |            v                                               |
         |   (( interrupt_before ))                                   |
         |     [human_approval] --(rejected)--------------------------+
         |            | approved                                      |
         v            v                                               |
        [execute_payment] --(declined)-------------------------------+
              |                                                       |
              v                                                       v
           [notify] <-------------------------------------------------+
              |
             END
```
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from ..checkpoint import Checkpoint, Checkpointer, RunStatus, SqliteCheckpointer
from ..errors import GraphError, RunNotResumableError
from ..graph import END, CompiledGraph, NodeInterrupt, RetryPolicy, RunContext, RunResult, StateGraph
from ..llm import LLMError
from .models import (
    APPROVED_DECISIONS,
    Decision,
    Intent,
    Notification,
    Order,
    RefundOutcome,
    RefundState,
    TriageResult,
)
from .notifications import NotificationGenerator, SqliteOutbox, TemplateNotificationGenerator
from .payments import PaymentDeclinedError, PaymentGateway, SqliteLedgerGateway, refund_idempotency_key
from .repository import OrderRepository, RepositoryError, SqliteOrderRepository
from .triage import KeywordTriageLLM, TriageClassifier

logger = logging.getLogger(__name__)

APPROVAL_THRESHOLD_CENTS = 5_000  # $50.00 -- refunds >= this need a human
HUMAN_GATE = "human_approval"


class RunNotAwaitingApprovalError(GraphError):
    """approve()/reject() called on a run that is not paused at the approval gate."""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _audit(node: str, event: str, **data: Any) -> dict[str, Any]:
    return {"node": node, "event": event, **data}


@dataclass(slots=True)
class RefundTools:
    """Everything the nodes touch outside the state -- injected, never global."""

    classifier: TriageClassifier
    orders: OrderRepository
    gateway: PaymentGateway
    notifier: NotificationGenerator
    outbox: SqliteOutbox | None = None


# --------------------------------------------------------------------------- #
# Nodes. Each returns a *partial* update; reducers merge audit_log / errors.
# --------------------------------------------------------------------------- #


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


def build_refund_graph(
    tools: RefundTools,
    *,
    checkpointer: Checkpointer,
    threshold_cents: int = APPROVAL_THRESHOLD_CENTS,
    max_steps: int = 25,
    sleep: Callable[[float], None] | None = None,
) -> CompiledGraph:
    io_retry = RetryPolicy(max_attempts=3, initial_backoff_s=0.2)
    g = StateGraph(RefundState)
    g.add_node("triage", make_triage_node(tools), retry=io_retry)
    g.add_node("lookup_order", make_lookup_node(tools), retry=RetryPolicy(3, 0.1, retry_on=(RepositoryError,)))
    g.add_node("evaluate_policy", make_policy_node(threshold_cents))
    g.add_node(HUMAN_GATE, human_approval)
    g.add_node("execute_payment", make_payment_node(tools), retry=io_retry)
    g.add_node("notify", make_notify_node(tools), retry=io_retry)

    g.set_entry_point("triage")
    g.add_conditional_edges("triage", route_after_triage, {"lookup": "lookup_order", "respond": "notify"})
    g.add_conditional_edges("lookup_order", route_after_lookup, {"evaluate": "evaluate_policy", "respond": "notify"})
    g.add_conditional_edges(
        "evaluate_policy",
        route_after_policy,
        {"pay": "execute_payment", "needs_human": HUMAN_GATE, "respond": "notify"},
    )
    g.add_conditional_edges(HUMAN_GATE, route_after_approval, {"pay": "execute_payment", "respond": "notify"})
    g.add_edge("execute_payment", "notify")
    g.add_edge("notify", END)
    kwargs: dict[str, Any] = {"sleep": sleep} if sleep is not None else {}
    return g.compile(checkpointer=checkpointer, interrupt_before=[HUMAN_GATE], max_steps=max_steps, **kwargs)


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
