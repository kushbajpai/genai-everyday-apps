"""CustomerRefundGraph operator CLI -- submit, approve, reject, inspect and time-travel refund runs.

    python labs/refund_cli.py reset
    python labs/refund_cli.py submit --run-id r-small --customer cust-ada "Please refund \\$24.99 for ORD-1001"
    python labs/refund_cli.py submit --run-id r-big   --customer cust-ada "Refund ORD-1002, wrong size"
    python labs/refund_cli.py pending
    python labs/refund_cli.py approve r-big --reviewer alice@support
    python labs/refund_cli.py history r-big
    python labs/refund_cli.py replay r-big r-big:0007
    python labs/refund_cli.py ledger

Each invocation is a fresh process with a fresh engine; all state is in SQLite
under $M08_LAB_DIR/refunds (default <tmp>/m08_lab/refunds). Offline by default;
--live uses Claude for triage and notification wording.
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from m08_graph_orchestration import GraphError  # noqa: E402
from m08_graph_orchestration.llm import AnthropicStructuredLLM, LLMError  # noqa: E402
from m08_graph_orchestration.refund import (  # noqa: E402
    DEMO_ORDERS,
    CustomerRefundGraph,
    LLMNotificationGenerator,
    RefundOutcome,
    SqliteLedgerGateway,
    TriageClassifier,
    format_usd,
)

DATA_DIR = Path(os.environ.get("M08_LAB_DIR", Path(tempfile.gettempdir()) / "m08_lab")) / "refunds"


def build(live: bool) -> CustomerRefundGraph:
    if live:
        llm = AnthropicStructuredLLM(effort="low")
        return CustomerRefundGraph.from_sqlite(
            str(DATA_DIR), classifier=TriageClassifier(llm), notifier=LLMNotificationGenerator(llm)
        )
    return CustomerRefundGraph.from_sqlite(str(DATA_DIR))


def show(o: RefundOutcome) -> None:
    print(f"run_id:    {o.run_id}")
    print(f"status:    {o.status}{'  (AWAITING APPROVAL)' if o.awaiting_approval else ''}")
    print(f"decision:  {o.decision}  -- {o.decision_reason}")
    if o.amount_cents is not None:
        print(f"amount:    {format_usd(o.amount_cents)} on {o.order_id}")
    if o.payment_id:
        print(f"payment:   {o.payment_id}")
    if o.notification:
        print(f"email:     {o.notification.subject}")
    print(f"head:      {o.checkpoint_id}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("reset")
    s = sub.add_parser("submit")
    s.add_argument("message")
    s.add_argument("--customer", required=True)
    s.add_argument("--run-id", default=None)
    a = sub.add_parser("approve")
    a.add_argument("run_id")
    a.add_argument("--reviewer", required=True)
    a.add_argument("--note", default="")
    r = sub.add_parser("reject")
    r.add_argument("run_id")
    r.add_argument("--reviewer", required=True)
    r.add_argument("--reason", required=True)
    for name in ("status", "history"):
        sub.add_parser(name).add_argument("run_id")
    rp = sub.add_parser("replay")
    rp.add_argument("run_id")
    rp.add_argument("checkpoint_id")
    sub.add_parser("pending")
    sub.add_parser("ledger")
    args = parser.parse_args(argv)
    # The CLI prints errors itself; -v shows engine logs (including tracebacks of failed nodes).
    logging.basicConfig(level=logging.INFO if args.verbose else logging.CRITICAL, format="%(levelname)s %(name)s: %(message)s")

    try:
        if args.cmd == "reset":
            shutil.rmtree(DATA_DIR, ignore_errors=True)
            build(False).tools.orders.seed()
            print(f"data dir: {DATA_DIR}")
            for o in DEMO_ORDERS:
                print(f"  {o.order_id}  {o.customer_id:<11} {format_usd(o.total_cents):>8}  {o.status}")
            return 0
        svc = build(args.live)
        match args.cmd:
            case "submit":
                show(svc.submit(customer_id=args.customer, message=args.message, run_id=args.run_id))
            case "approve":
                show(svc.approve(args.run_id, reviewer=args.reviewer, note=args.note))
            case "reject":
                show(svc.reject(args.run_id, reviewer=args.reviewer, reason=args.reason))
            case "status":
                show(svc.status(args.run_id))
            case "replay":
                show(svc.replay(args.run_id, args.checkpoint_id))
            case "pending":
                items = svc.pending_approvals()
                print(f"{len(items)} run(s) awaiting approval")
                for o in items:
                    print(f"  {o.run_id}: {format_usd(o.amount_cents or 0)} on {o.order_id}")
            case "history":
                print(f"{'checkpoint':<13} {'source':<10} {'node':<16} {'next':<16} {'status':<12} decision")
                for cp in reversed(svc.history(args.run_id)):
                    print(
                        f"{cp.checkpoint_id:<13} {cp.source.value:<10} {cp.node or '-':<16} "
                        f"{cp.next_node or '-':<16} {cp.status.value:<12} {cp.values.get('decision', '-')}"
                    )
            case "ledger":
                gw = svc.tools.gateway
                assert isinstance(gw, SqliteLedgerGateway)
                for o in DEMO_ORDERS:
                    order = svc.tools.orders.get_order(o.order_id)
                    assert order is not None
                    print(
                        f"  {o.order_id}: refunds issued={gw.refund_count(o.order_id)} "
                        f"total={format_usd(gw.total_refunded(o.order_id))} order.refunded={format_usd(order.refunded_cents)}"
                    )
        return 0
    except (GraphError, LLMError, ValueError) as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
