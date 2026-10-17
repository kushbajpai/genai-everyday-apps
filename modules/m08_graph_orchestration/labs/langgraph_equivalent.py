"""The refund approval gate in LangGraph -- a side-by-side with our custom engine.

Optional lab: requires `pip install langgraph` (not needed by the tests).
It uses the in-memory saver; for durable state install
`langgraph-checkpoint-sqlite` and swap in `SqliteSaver`.

    python labs/langgraph_equivalent.py
"""

from __future__ import annotations

import hashlib
import operator
import sys
from typing import Annotated, Any, TypedDict

try:
    from langchain_core.runnables import RunnableConfig
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import Command, interrupt
except ImportError:  # keep the lab optional
    print("langgraph is not installed: pip install langgraph  (this lab is optional)")
    sys.exit(0)

THRESHOLD_CENTS = 5_000
LEDGER: dict[str, int] = {}  # idempotency_key -> amount (stand-in for the payment processor)


class State(TypedDict, total=False):
    order_id: str
    amount_cents: int
    decision: str
    payment_id: str
    audit_log: Annotated[list[str], operator.add]  # reducer, same idea as our append_list


def evaluate_policy(state: State) -> dict[str, Any]:
    decision = "auto_approved" if state["amount_cents"] < THRESHOLD_CENTS else "pending_human"
    return {"decision": decision, "audit_log": [f"policy:{decision}"]}


def human_approval(state: State) -> dict[str, Any]:
    # interrupt() raises on first execution; on resume it returns the Command(resume=...) value.
    answer = interrupt({"question": "approve refund?", "amount_cents": state["amount_cents"]})
    decision = "human_approved" if answer["approved"] else "human_rejected"
    return {"decision": decision, "audit_log": [f"human:{decision}:{answer['reviewer']}"]}


def execute_payment(state: State, config: RunnableConfig) -> dict[str, Any]:
    key = f"refund:{config['configurable']['thread_id']}:{state['order_id']}"
    LEDGER.setdefault(key, state["amount_cents"])  # idempotent by key
    return {"payment_id": "pay_" + hashlib.sha256(key.encode()).hexdigest()[:16], "audit_log": ["payment:ok"]}


def notify(state: State) -> dict[str, Any]:
    return {"audit_log": [f"notify:{state['decision']}"]}


def route_policy(state: State) -> str:
    return {"auto_approved": "execute_payment", "pending_human": "human_approval"}[state["decision"]]


def route_approval(state: State) -> str:
    return "execute_payment" if state["decision"] == "human_approved" else "notify"


def build() -> Any:
    g = StateGraph(State)
    g.add_node("evaluate_policy", evaluate_policy)
    g.add_node("human_approval", human_approval)
    g.add_node("execute_payment", execute_payment)
    g.add_node("notify", notify)
    g.add_edge(START, "evaluate_policy")
    g.add_conditional_edges("evaluate_policy", route_policy, ["execute_payment", "human_approval"])
    g.add_conditional_edges("human_approval", route_approval, ["execute_payment", "notify"])
    g.add_edge("execute_payment", "notify")
    g.add_edge("notify", END)
    return g.compile(checkpointer=InMemorySaver())


def main() -> None:
    app = build()
    cfg = {"configurable": {"thread_id": "lg-big"}}
    first = app.invoke({"order_id": "ORD-1002", "amount_cents": 18_900, "audit_log": []}, cfg)
    pending = first.get("__interrupt__", [])
    print(f"paused: {bool(pending)}  next={app.get_state(cfg).next}  payload={pending[0].value if pending else None}")

    final = app.invoke(Command(resume={"approved": True, "reviewer": "alice"}), cfg)
    print(f"final decision: {final['decision']}")
    print(f"audit log: {final['audit_log']}")

    # Time travel: find the checkpoint whose next node is execute_payment and replay from it.
    history = list(app.get_state_history(cfg))
    before_pay = next(s for s in history if s.next == ("execute_payment",))
    app.invoke(None, before_pay.config)
    print(f"checkpoints in history: {len(history)}; ledger entries after replay: {len(LEDGER)}")


if __name__ == "__main__":
    main()
