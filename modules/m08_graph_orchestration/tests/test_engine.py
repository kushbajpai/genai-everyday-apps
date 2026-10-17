"""Unit tests for the custom graph engine: reducers, routing, cycles, checkpoints, interrupts, time travel."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, TypedDict

import pytest

from m08_graph_orchestration import (
    END,
    START,
    CheckpointSource,
    ConcurrentUpdateError,
    GraphDefinitionError,
    GraphRecursionError,
    InMemoryCheckpointer,
    InvalidUpdateError,
    NodeExecutionError,
    NodeInterrupt,
    RetryPolicy,
    RunContext,
    RunNotResumableError,
    RunStatus,
    SqliteCheckpointer,
    StateGraph,
    ThreadExistsError,
    TransientError,
    add_int,
    append_list,
    merge_dict,
)
from m08_graph_orchestration.checkpoint import Checkpoint


class LoopState(TypedDict, total=False):
    count: Annotated[int, add_int]
    log: Annotated[list[str], append_list]
    meta: Annotated[dict[str, Any], merge_dict]
    verdict: str


def _counter_graph(limit: int = 3, **compile_kwargs: Any):
    def work(state: LoopState) -> dict[str, Any]:
        return {"count": 1, "log": f"work#{state.get('count', 0) + 1}"}

    def judge(state: LoopState) -> dict[str, Any]:
        return {"verdict": "done" if state["count"] >= limit else "again"}

    g = StateGraph(LoopState)
    g.add_node("work", work)
    g.add_node("judge", judge)
    g.set_entry_point("work")
    g.add_edge("work", "judge")
    g.add_conditional_edges("judge", lambda s: s["verdict"], {"again": "work", "done": END})
    return g.compile(**compile_kwargs)


# ----------------------------------------------------------------- reducers #
def test_reducers_are_pure() -> None:
    original = ["a"]
    assert append_list(original, "b") == ["a", "b"]
    assert append_list(original, ["b", "c"]) == ["a", "b", "c"]
    assert original == ["a"]
    assert merge_dict({"x": 1}, {"y": 2}) == {"x": 1, "y": 2}
    assert add_int(None, 2) == 2
    with pytest.raises(TypeError):
        add_int(1, True)


def test_cycle_runs_until_router_exits_and_reducers_accumulate() -> None:
    graph = _counter_graph(limit=3)
    result = graph.invoke({"count": 0, "meta": {"a": 1}}, thread_id="t1")
    assert result.status is RunStatus.COMPLETED
    assert result.values["count"] == 3
    assert result.values["log"] == ["work#1", "work#2", "work#3"]
    # 1 input + 6 node steps (work/judge x3)
    history = graph.get_history("t1")
    assert len(history) == 7
    assert [cp.seq for cp in history] == list(range(7, 0, -1))
    assert history[-1].source is CheckpointSource.INPUT


def test_recursion_limit_stops_unbounded_cycle_and_persists_failure() -> None:
    graph = _counter_graph(limit=10_000, max_steps=5)
    with pytest.raises(GraphRecursionError):
        graph.invoke({}, thread_id="loop")
    head = graph.get_state("loop")
    assert head.status is RunStatus.FAILED
    assert "max_steps" in (head.error or "")


# ----------------------------------------------------------- definition #
def test_compile_rejects_bad_topologies() -> None:
    g = StateGraph(LoopState)
    g.add_node("a", lambda s: None)
    with pytest.raises(GraphDefinitionError, match="entry point"):
        g.compile()
    g.set_entry_point("a")
    with pytest.raises(GraphDefinitionError, match="without outgoing"):
        g.compile()
    g.add_edge("a", END)
    g.add_node("orphan", lambda s: None)
    g.add_edge("orphan", END)
    with pytest.raises(GraphDefinitionError, match="unreachable"):
        g.compile()
    with pytest.raises(GraphDefinitionError, match="already has an outgoing edge"):
        g.add_edge("a", "orphan")


def test_unknown_channel_and_non_json_updates_fail_at_the_node() -> None:
    g = StateGraph(LoopState)
    g.add_node("bad", lambda s: {"nope": 1})
    g.add_edge(START, "bad")
    g.add_edge("bad", END)
    graph = g.compile()
    with pytest.raises(NodeExecutionError) as exc_info:
        graph.invoke({}, thread_id="x")
    assert isinstance(exc_info.value.cause, InvalidUpdateError)
    assert graph.get_state("x").status is RunStatus.FAILED

    g2 = StateGraph(LoopState)
    g2.add_node("bad", lambda s: {"verdict": object()})
    g2.set_entry_point("bad")
    g2.add_edge("bad", END)
    with pytest.raises(NodeExecutionError, match="non-JSON"):
        g2.compile().invoke({}, thread_id="y")


def test_router_returning_unmapped_key_is_a_routing_error() -> None:
    g = StateGraph(LoopState)
    g.add_node("a", lambda s: {"verdict": "surprise"})
    g.set_entry_point("a")
    g.add_conditional_edges("a", lambda s: s["verdict"], {"ok": END})
    with pytest.raises(NodeExecutionError, match="surprise"):
        g.compile().invoke({}, thread_id="r")


def test_nodes_cannot_mutate_persisted_state() -> None:
    def sneaky(state: LoopState) -> None:
        state["log"].append("mutated!")  # mutation of the copy must not leak

    g = StateGraph(LoopState)
    g.add_node("sneaky", sneaky)
    g.set_entry_point("sneaky")
    g.add_edge("sneaky", END)
    graph = g.compile()
    result = graph.invoke({"log": ["original"]}, thread_id="m")
    assert result.values["log"] == ["original"]


# ---------------------------------------------------------------- retries #
def test_retry_policy_retries_transient_errors_only() -> None:
    calls = {"n": 0}
    sleeps: list[float] = []

    def flaky(state: LoopState, ctx: RunContext) -> dict[str, Any]:
        calls["n"] += 1
        if ctx.attempt < 3:
            raise TransientError("timeout")
        return {"verdict": f"ok after {ctx.attempt}"}

    g = StateGraph(LoopState)
    g.add_node("flaky", flaky, retry=RetryPolicy(max_attempts=3, initial_backoff_s=0.1))
    g.set_entry_point("flaky")
    g.add_edge("flaky", END)
    result = g.compile(sleep=sleeps.append).invoke({}, thread_id="f")
    assert result.values["verdict"] == "ok after 3"
    assert sleeps == [0.1, 0.2]

    def broken(state: LoopState) -> None:
        raise ValueError("bug")

    g2 = StateGraph(LoopState)
    g2.add_node("broken", broken, retry=RetryPolicy(max_attempts=5))
    g2.set_entry_point("broken")
    g2.add_edge("broken", END)
    with pytest.raises(NodeExecutionError):
        g2.compile(sleep=sleeps.append).invoke({}, thread_id="b")
    assert len(sleeps) == 2  # no retries for non-transient errors


def test_failed_run_can_be_resumed_after_fix() -> None:
    state = {"healthy": False}

    def dependent(s: LoopState) -> dict[str, Any]:
        if not state["healthy"]:
            raise RuntimeError("downstream is down")
        return {"verdict": "recovered"}

    g = StateGraph(LoopState)
    g.add_node("dependent", dependent)
    g.set_entry_point("dependent")
    g.add_edge("dependent", END)
    graph = g.compile()
    with pytest.raises(NodeExecutionError):
        graph.invoke({}, thread_id="heal")
    state["healthy"] = True
    result = graph.resume("heal")
    assert result.status is RunStatus.COMPLETED
    assert result.values["verdict"] == "recovered"


# ------------------------------------------------------------- interrupts #
class GateState(TypedDict, total=False):
    plan: str
    approved: bool
    executed: Annotated[int, add_int]


def _gated_graph(checkpointer: Any):
    g = StateGraph(GateState)
    g.add_node("plan", lambda s: {"plan": "drop table"})
    g.add_node("execute", lambda s: {"executed": 1})
    g.set_entry_point("plan")
    g.add_edge("plan", "execute")
    g.add_edge("execute", END)
    return g.compile(checkpointer=checkpointer, interrupt_before=["execute"])


def test_interrupt_before_halts_and_resume_in_new_engine_continues(tmp_path: Path) -> None:
    db = tmp_path / "cp.db"
    first = _gated_graph(SqliteCheckpointer(db))
    halted = first.invoke({}, thread_id="hitl")
    assert halted.status is RunStatus.INTERRUPTED
    assert halted.next_node == "execute"
    assert halted.values.get("executed") is None
    assert halted.interrupt and halted.interrupt["kind"] == "before"

    # a brand-new engine + connection (what a fresh process would build)
    second = _gated_graph(SqliteCheckpointer(db))
    done = second.resume("hitl", update={"approved": True})
    assert done.status is RunStatus.COMPLETED
    assert done.values["executed"] == 1
    assert done.values["approved"] is True
    sources = [cp.source for cp in reversed(second.get_history("hitl"))]
    assert sources == [
        CheckpointSource.INPUT,
        CheckpointSource.LOOP,
        CheckpointSource.INTERRUPT,
        CheckpointSource.UPDATE,
        CheckpointSource.LOOP,
    ]
    with pytest.raises(RunNotResumableError):
        second.resume("hitl")


def test_pending_head_does_not_bypass_gate() -> None:
    """A crash between steps must not become a way around an approval gate."""
    cpr = InMemoryCheckpointer()
    graph = _gated_graph(cpr)
    graph.invoke({}, thread_id="crash")
    # simulate a crash that lost the interrupt checkpoint: rebuild history up to 'plan' done
    crashed = InMemoryCheckpointer()
    for cp in reversed(cpr.list("crash")[1:]):
        crashed.put(cp, expected_head=crashed.get("crash").checkpoint_id if crashed.get("crash") else None)
    graph2 = _gated_graph(crashed)
    assert graph2.get_state("crash").status is RunStatus.PENDING
    result = graph2.resume("crash")
    assert result.status is RunStatus.INTERRUPTED  # gate still holds


def test_dynamic_node_interrupt_and_resume() -> None:
    def ask(state: GateState) -> dict[str, Any]:
        if "approved" not in state:
            raise NodeInterrupt("need a decision", {"question": "ok?"})
        return {"plan": "go" if state["approved"] else "stop"}

    g = StateGraph(GateState)
    g.add_node("ask", ask)
    g.set_entry_point("ask")
    g.add_edge("ask", END)
    graph = g.compile()
    halted = graph.invoke({}, thread_id="dyn")
    assert halted.status is RunStatus.INTERRUPTED
    assert halted.interrupt == {"node": "ask", "kind": "dynamic", "reason": "need a decision", "payload": {"question": "ok?"}}
    assert graph.resume("dyn", update={"approved": True}).values["plan"] == "go"


def test_invoke_rejects_existing_thread() -> None:
    graph = _counter_graph()
    graph.invoke({}, thread_id="dup")
    with pytest.raises(ThreadExistsError):
        graph.invoke({}, thread_id="dup")


def test_update_state_as_node_reroutes() -> None:
    graph = _counter_graph(limit=100, interrupt_before=["work"])
    first = graph.invoke({}, thread_id="edit")
    assert first.status is RunStatus.INTERRUPTED
    # pretend the judge said "done": the next node is re-routed to END
    cp = graph.update_state("edit", {"verdict": "done"}, as_node="judge")
    assert cp.status is RunStatus.COMPLETED and cp.next_node is None
    with pytest.raises(RunNotResumableError):
        graph.resume("edit")


# ------------------------------------------------------------- time travel #
def test_replay_forks_from_historical_checkpoint_without_touching_original() -> None:
    graph = _counter_graph(limit=3)
    graph.invoke({}, thread_id="tt")
    history = graph.get_history("tt")
    after_first_work = next(cp for cp in reversed(history) if cp.node == "work")
    original_ids = [cp.checkpoint_id for cp in history]

    result = graph.replay("tt", after_first_work.checkpoint_id, update={"count": 1})
    # count was 1 at that checkpoint, +1 via reducer = 2, then loop continues to >= 3
    assert result.status is RunStatus.COMPLETED
    assert result.values["count"] == 3
    new_history = graph.get_history("tt")
    assert [cp.checkpoint_id for cp in new_history][-len(original_ids):] == original_ids
    fork = next(cp for cp in new_history if cp.source is CheckpointSource.FORK)
    assert fork.parent_id == after_first_work.checkpoint_id


# ------------------------------------------------------------- checkpointer #
@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_checkpointer_optimistic_concurrency(backend: str, tmp_path: Path) -> None:
    cpr = InMemoryCheckpointer() if backend == "memory" else SqliteCheckpointer(tmp_path / "c.db")
    base = Checkpoint("t", 1, None, 0, {"a": 1}, "n", RunStatus.PENDING, CheckpointSource.INPUT)
    cpr.put(base, expected_head=None)
    winner = Checkpoint("t", 2, base.checkpoint_id, 1, {"a": 2}, None, RunStatus.COMPLETED, CheckpointSource.LOOP)
    loser = Checkpoint("t", 2, base.checkpoint_id, 1, {"a": 3}, None, RunStatus.COMPLETED, CheckpointSource.LOOP)
    cpr.put(winner, expected_head=base.checkpoint_id)
    with pytest.raises(ConcurrentUpdateError):
        cpr.put(loser, expected_head=base.checkpoint_id)
    assert cpr.get("t").values == {"a": 2}
    assert cpr.get("t", "t:0001").values == {"a": 1}
    assert [c.seq for c in cpr.list("t")] == [2, 1]
    assert cpr.threads() == ["t"]


def test_sqlite_checkpointer_roundtrip_survives_reopen(tmp_path: Path) -> None:
    db = tmp_path / "persist.db"
    graph = _counter_graph(limit=2, checkpointer=SqliteCheckpointer(db))
    graph.invoke({"meta": {"k": "v"}}, thread_id="p")
    reopened = SqliteCheckpointer(db)
    head = reopened.get("p")
    assert head is not None
    assert head.values["meta"] == {"k": "v"}
    assert head.status is RunStatus.COMPLETED
    assert len(reopened.list("p")) == 5
