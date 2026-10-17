"""Benchmark harness for the CustomerRefundGraph capstone.

Covers: auto-approval path, human interrupt/resume (in a new engine instance),
rejection, the exactly-$50 boundary, time-travel replay, payment idempotency,
crash/retry safety, authorization and LLM failure handling.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from m08_graph_orchestration import (
    ConcurrentUpdateError,
    NodeExecutionError,
    RunNotResumableError,
    RunStatus,
    ScriptedLLM,
    ThreadNotFoundError,
)
from m08_graph_orchestration.llm import LLMRefusalError
from m08_graph_orchestration.refund import (
    CustomerRefundGraph,
    Decision,
    IdempotencyConflictError,
    Intent,
    Order,
    PaymentReceipt,
    RunNotAwaitingApprovalError,
    SqliteLedgerGateway,
    TransientPaymentError,
    TriageClassifier,
    TriageResult,
    refund_idempotency_key,
)


def _gateway(svc: CustomerRefundGraph) -> SqliteLedgerGateway:
    gw = svc.tools.gateway
    assert isinstance(gw, SqliteLedgerGateway)
    return gw


# ------------------------------------------------------------ auto approve #
def test_small_refund_is_auto_approved_paid_and_notified(refund_service: CustomerRefundGraph) -> None:
    out = refund_service.submit(
        customer_id="cust-ada", message="Please refund $24.99 for ORD-1001, it arrived broken", run_id="small"
    )
    assert out.status == "completed"
    assert out.decision == Decision.AUTO_APPROVED
    assert out.amount_cents == 2_499
    assert out.payment_id is not None
    assert out.notification is not None and "$24.99" in out.notification.body
    assert _gateway(refund_service).refund_count("ORD-1001") == 1
    assert refund_service.tools.orders.get_order("ORD-1001").refunded_cents == 2_499
    nodes = [cp.node for cp in reversed(refund_service.history("small"))]
    assert "human_approval" not in nodes
    assert nodes[-2:] == ["execute_payment", "notify"]


def test_just_below_threshold_auto_approves(refund_service: CustomerRefundGraph) -> None:
    out = refund_service.submit(customer_id="cust-ada", message="refund $49.99 on ORD-1002 please", run_id="b4999")
    assert out.decision == Decision.AUTO_APPROVED
    assert out.amount_cents == 4_999


# ---------------------------------------------------------- human approval #
def test_exactly_fifty_dollars_requires_human(refund_service: CustomerRefundGraph) -> None:
    out = refund_service.submit(customer_id="cust-ada", message="I want a refund for ORD-1003", run_id="b5000")
    assert out.amount_cents == 5_000
    assert out.status == "interrupted"
    assert out.awaiting_approval is True
    assert out.decision == Decision.PENDING_HUMAN
    assert _gateway(refund_service).refund_count() == 0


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


def test_rejection_path_never_pays_and_notifies_customer(refund_service: CustomerRefundGraph) -> None:
    refund_service.submit(customer_id="cust-grace", message="refund ORD-2001", run_id="rej")
    out = refund_service.reject("rej", reviewer="carol", reason="item was used")
    assert out.status == "completed"
    assert out.decision == Decision.HUMAN_REJECTED
    assert out.payment_id is None
    assert out.notification is not None and "item was used" in out.notification.body
    assert _gateway(refund_service).refund_count() == 0
    assert refund_service.tools.outbox.count("cust-grace") == 1


def test_approve_validation(refund_service: CustomerRefundGraph) -> None:
    refund_service.submit(customer_id="cust-ada", message="refund $5 for ORD-1001", run_id="auto")
    with pytest.raises(RunNotResumableError):
        refund_service.approve("auto", reviewer="alice")
    refund_service.submit(customer_id="cust-ada", message="refund ORD-1002", run_id="needs")
    with pytest.raises(ValueError):
        refund_service.approve("needs", reviewer="  ")
    with pytest.raises(ValueError):
        refund_service.reject("needs", reviewer="alice", reason="")


def test_resume_without_decision_reinterrupts(refund_service: CustomerRefundGraph) -> None:
    refund_service.submit(customer_id="cust-ada", message="refund ORD-1002", run_id="nodecision")
    result = refund_service.graph.resume("nodecision")
    assert result.status is RunStatus.INTERRUPTED
    assert result.interrupt and result.interrupt["kind"] == "dynamic"
    assert _gateway(refund_service).refund_count() == 0
    # dynamic interrupt at the gate is NOT "awaiting approval" in the strict sense, but next_node is the gate
    out = refund_service.approve("nodecision", reviewer="alice")
    assert out.decision == Decision.HUMAN_APPROVED


def test_concurrent_approvals_only_one_wins(data_dir: Path) -> None:
    svc = CustomerRefundGraph.from_sqlite(str(data_dir))
    svc.tools.orders.seed()
    svc.submit(customer_id="cust-ada", message="refund ORD-1002", run_id="race")
    head = svc.graph.get_state("race")
    # Approver A wins the race.
    svc.approve("race", reviewer="alice")
    # Approver B read the same head before A wrote: its write must be refused.
    stale = head.__class__(
        thread_id=head.thread_id, seq=head.seq + 1, parent_id=head.checkpoint_id, step=head.step,
        values=head.values, next_node=head.next_node, status=head.status, source=head.source,
    )
    with pytest.raises(ConcurrentUpdateError):
        svc.checkpointer.put(stale, expected_head=head.checkpoint_id)
    assert _gateway(svc).refund_count() == 1


# --------------------------------------------------------------- idempotency #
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


def test_replay_from_triage_reevaluates_against_current_world(refund_service: CustomerRefundGraph) -> None:
    refund_service.submit(customer_id="cust-ada", message="refund $10 for ORD-1001", run_id="world")
    first_cp = refund_service.history("world")[-1]  # the input checkpoint
    # The first run refunded $10; replaying from the start re-reads the order (balance changed)
    # but the idempotency key still pins the payment.
    out = refund_service.replay("world", first_cp.checkpoint_id)
    assert out.decision == Decision.AUTO_APPROVED
    assert _gateway(refund_service).refund_count("ORD-1001") == 1


def test_replay_full_refund_from_start_is_denied_by_policy(refund_service: CustomerRefundGraph) -> None:
    refund_service.submit(customer_id="cust-grace", message="refund ORD-2001", run_id="full")
    refund_service.approve("full", reviewer="alice")
    out = refund_service.replay("full", refund_service.history("full")[-1].checkpoint_id)
    assert out.decision == Decision.DENIED
    assert "nothing left" in (out.decision_reason or "")
    assert _gateway(refund_service).refund_count("ORD-2001") == 1


def test_gateway_idempotency_semantics(tmp_path: Path) -> None:
    gw = SqliteLedgerGateway(tmp_path / "p.db")
    key = refund_idempotency_key("run-1", "ORD-1")
    a = gw.refund(order_id="ORD-1", amount_cents=100, currency="USD", idempotency_key=key)
    b = gw.refund(order_id="ORD-1", amount_cents=100, currency="USD", idempotency_key=key)
    assert a.payment_id == b.payment_id and not a.replayed and b.replayed
    with pytest.raises(IdempotencyConflictError):
        gw.refund(order_id="ORD-1", amount_cents=999, currency="USD", idempotency_key=key)
    assert gw.refund_count() == 1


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


def test_declined_payment_routes_to_notification(data_dir: Path) -> None:
    gw = SqliteLedgerGateway(data_dir / "payments.db", declined_orders=frozenset({"ORD-1001"}))
    svc = CustomerRefundGraph.from_sqlite(str(data_dir), gateway=gw)
    svc.tools.orders.seed()
    out = svc.submit(customer_id="cust-ada", message="refund $5 for ORD-1001", run_id="decl")
    assert out.status == "completed"
    assert out.payment_id is None
    assert out.notification is not None and "declined" in out.notification.body


def test_payment_node_refuses_unapproved_decision(refund_service: CustomerRefundGraph) -> None:
    refund_service.submit(customer_id="cust-ada", message="refund ORD-1002", run_id="tamper")
    # An operator bug forces the run to the payment node without approval.
    refund_service.graph.update_state("tamper", {"decision": Decision.PENDING_HUMAN.value}, as_node="evaluate_policy")
    # Router sends it back to the gate; force-feed a bad decision through the gate's router instead:
    refund_service.graph.update_state("tamper", {"decision": Decision.HUMAN_APPROVED.value}, as_node="human_approval")
    refund_service.graph.update_state("tamper", {"decision": Decision.DENIED.value})
    with pytest.raises(NodeExecutionError, match="payment attempted"):
        refund_service.graph.resume("tamper")
    assert _gateway(refund_service).refund_count() == 0


# ------------------------------------------------------------- other routes #
def test_policy_denials(refund_service: CustomerRefundGraph) -> None:
    too_much = refund_service.submit(customer_id="cust-ada", message="refund $30 on ORD-1001", run_id="over")
    assert too_much.decision == Decision.DENIED
    cancelled = refund_service.submit(customer_id="cust-grace", message="refund ORD-2002", run_id="canc")
    assert cancelled.decision == Decision.DENIED
    assert _gateway(refund_service).refund_count() == 0


def test_other_customers_order_is_not_found(refund_service: CustomerRefundGraph) -> None:
    out = refund_service.submit(customer_id="cust-grace", message="refund ORD-1002", run_id="idor")
    assert out.decision == Decision.NOT_APPLICABLE
    assert out.notification is not None and "could not find" in out.notification.subject.lower()


def test_non_refund_intents(refund_service: CustomerRefundGraph) -> None:
    status = refund_service.submit(customer_id="cust-grace", message="Where is ORD-2001?", run_id="st")
    assert status.notification is not None and "shipped" in status.notification.body
    other = refund_service.submit(customer_id="cust-ada", message="Do you sell gift cards?", run_id="oth")
    assert other.decision == Decision.NOT_APPLICABLE
    no_id = refund_service.submit(customer_id="cust-ada", message="I want a refund", run_id="noid")
    assert no_id.notification is not None and "order number" in no_id.notification.body


def test_llm_classifier_via_scripted_fake_and_refusal(data_dir: Path) -> None:
    scripted = ScriptedLLM(
        [
            TriageResult(intent=Intent.REFUND_REQUEST, order_id="ORD-9999", reason="invented", confidence=0.99),
            LLMRefusalError("refused"),
        ]
    )
    svc = CustomerRefundGraph.from_sqlite(str(data_dir), classifier=TriageClassifier(scripted))
    svc.tools.orders.seed()
    invented = svc.submit(customer_id="cust-ada", message="refund my last order", run_id="inv")
    assert invented.order_id is None  # guardrail discarded the hallucinated id
    refused = svc.submit(customer_id="cust-ada", message="refund ORD-1001", run_id="ref")
    assert refused.status == "completed"
    assert refused.decision == Decision.NOT_APPLICABLE
    assert svc.history("ref")[0].values["errors"][0].startswith("triage:")
    assert "<customer_message>" in scripted.calls[0].user


def test_low_confidence_refund_is_downgraded(data_dir: Path) -> None:
    scripted = ScriptedLLM(
        [TriageResult(intent=Intent.REFUND_REQUEST, order_id="ORD-1001", reason="unsure", confidence=0.3)]
    )
    svc = CustomerRefundGraph.from_sqlite(str(data_dir), classifier=TriageClassifier(scripted))
    svc.tools.orders.seed()
    out = svc.submit(customer_id="cust-ada", message="maybe refund ORD-1001?", run_id="low")
    assert out.decision == Decision.NOT_APPLICABLE
    assert _gateway(svc).refund_count() == 0


def test_status_and_unknown_run(refund_service: CustomerRefundGraph) -> None:
    refund_service.submit(customer_id="cust-ada", message="refund ORD-1002", run_id="s1")
    assert refund_service.status("s1").awaiting_approval
    with pytest.raises(ThreadNotFoundError):
        refund_service.status("missing")
    with pytest.raises(RunNotAwaitingApprovalError):
        # move the run off the gate (operator re-routes it to notify), then try to approve
        refund_service.graph.update_state("s1", {"decision": Decision.DENIED.value}, as_node="evaluate_policy")
        refund_service.approve("s1", reviewer="alice")


def test_order_model_refundable() -> None:
    o = Order(order_id="X", customer_id="c", total_cents=100, refunded_cents=40, status="delivered", placed_at="d")
    assert o.refundable_cents == 60
    assert RunStatus.COMPLETED.value == "completed"
