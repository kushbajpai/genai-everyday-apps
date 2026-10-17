"""A small, production-minded state-graph engine.

Concepts (deliberately close to LangGraph so the knowledge transfers):

* ``StateGraph(schema)`` -- a builder. Nodes are functions ``(state) -> update``
  or ``(state, ctx) -> update``. Edges are static (``add_edge``) or conditional
  (``add_conditional_edges`` with a router function and a path map).
* ``compile(...)`` validates the topology and returns a :class:`CompiledGraph`.
* Execution is a loop: run node -> fold update through reducers -> route ->
  write checkpoint -> repeat until ``END``, an interrupt, or a failure.
* Every step is checkpointed, so a run can be paused (interrupts), resumed in
  another process, edited (``update_state``) and replayed from any historical
  checkpoint (time travel).

This engine runs exactly one node per step (no parallel fan-out). That keeps
the semantics easy to reason about; LangGraph's Pregel runtime adds parallel
"super-steps" on top of the same ideas.
"""

from __future__ import annotations

import copy
import inspect
import logging
import time
import uuid
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Final

from .checkpoint import Checkpoint, Checkpointer, CheckpointSource, InMemoryCheckpointer, RunStatus
from .errors import (
    GraphDefinitionError,
    GraphRecursionError,
    InvalidUpdateError,
    NodeExecutionError,
    RoutingError,
    RunNotResumableError,
    ThreadExistsError,
    ThreadNotFoundError,
    TransientError,
)
from .state import StateSchema

logger = logging.getLogger(__name__)

START: Final = "__start__"
END: Final = "__end__"

State = dict[str, Any]
Update = Mapping[str, Any] | None
Router = Callable[[State], str]


@dataclass(frozen=True, slots=True)
class RunContext:
    """Execution metadata passed to nodes that accept a second parameter.

    ``thread_id`` is the stable run id -- the right seed for idempotency keys,
    because it survives process restarts, resumes and replays.
    """

    thread_id: str
    node: str
    step: int
    attempt: int
    parent_checkpoint_id: str


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Per-node retry with exponential backoff. Only ``retry_on`` exceptions are retried."""

    max_attempts: int = 1
    initial_backoff_s: float = 0.0
    backoff_multiplier: float = 2.0
    max_backoff_s: float = 30.0
    retry_on: tuple[type[BaseException], ...] = (TransientError,)

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")

    def backoff(self, attempt: int) -> float:
        return min(self.initial_backoff_s * self.backoff_multiplier ** (attempt - 1), self.max_backoff_s)


class NodeInterrupt(Exception):  # noqa: N818 - mirrors LangGraph naming; it is a control-flow signal
    """Raised *inside* a node to halt the run dynamically (e.g. "need a human").

    The node's partial work is discarded; on resume the node runs again from
    the top, so code before the raise must be idempotent.
    """

    def __init__(self, reason: str, payload: Mapping[str, Any] | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.payload = dict(payload or {})


@dataclass(frozen=True, slots=True)
class RunResult:
    """What ``invoke`` / ``resume`` / ``replay`` return: the head after the run stopped."""

    thread_id: str
    status: RunStatus
    values: State
    next_node: str | None
    checkpoint_id: str
    interrupt: dict[str, Any] | None = None
    error: str | None = None

    @classmethod
    def from_checkpoint(cls, cp: Checkpoint) -> RunResult:
        return cls(
            thread_id=cp.thread_id,
            status=cp.status,
            values=cp.values,
            next_node=cp.next_node,
            checkpoint_id=cp.checkpoint_id,
            interrupt=cp.interrupt,
            error=cp.error,
        )


@dataclass(slots=True)
class _NodeSpec:
    name: str
    fn: Callable[..., Update]
    wants_ctx: bool
    retry: RetryPolicy


@dataclass(slots=True)
class _ConditionalEdge:
    router: Router
    path_map: dict[str, str] | None


def _accepts_context(fn: Callable[..., Any]) -> bool:
    try:
        params = [
            p
            for p in inspect.signature(fn).parameters.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
    except (TypeError, ValueError):
        return False
    return len(params) >= 2


class StateGraph:
    """Builder for a cyclical state machine over a ``TypedDict`` schema."""

    def __init__(self, schema: type) -> None:
        self._schema = StateSchema(schema)
        self._nodes: dict[str, _NodeSpec] = {}
        self._edges: dict[str, str] = {}
        self._conditional: dict[str, _ConditionalEdge] = {}

    def add_node(self, name: str, fn: Callable[..., Update], *, retry: RetryPolicy | None = None) -> StateGraph:
        if name in (START, END):
            raise GraphDefinitionError(f"{name!r} is reserved")
        if name in self._nodes:
            raise GraphDefinitionError(f"duplicate node {name!r}")
        self._nodes[name] = _NodeSpec(name, fn, _accepts_context(fn), retry or RetryPolicy())
        return self

    def add_edge(self, source: str, target: str) -> StateGraph:
        self._check_single_exit(source)
        self._edges[source] = target
        return self

    def set_entry_point(self, node: str) -> StateGraph:
        return self.add_edge(START, node)

    def add_conditional_edges(
        self, source: str, router: Router, path_map: Mapping[str, str] | None = None
    ) -> StateGraph:
        self._check_single_exit(source)
        self._conditional[source] = _ConditionalEdge(router, dict(path_map) if path_map is not None else None)
        return self

    def _check_single_exit(self, source: str) -> None:
        if source == END:
            raise GraphDefinitionError("END cannot have outgoing edges")
        if source in self._edges or source in self._conditional:
            raise GraphDefinitionError(
                f"node {source!r} already has an outgoing edge; use one conditional edge to branch"
            )

    def compile(
        self,
        *,
        checkpointer: Checkpointer | None = None,
        interrupt_before: Iterable[str] = (),
        interrupt_after: Iterable[str] = (),
        max_steps: int = 50,
        sleep: Callable[[float], None] = time.sleep,
    ) -> CompiledGraph:
        """Validate the topology and freeze it into an executable graph."""
        interrupt_before, interrupt_after = tuple(interrupt_before), tuple(interrupt_after)
        known = set(self._nodes)
        if START not in self._edges and START not in self._conditional:
            raise GraphDefinitionError("no entry point: call set_entry_point() or add_edge(START, ...)")
        targets: set[str] = set()
        for src, dst in self._edges.items():
            if src != START and src not in known:
                raise GraphDefinitionError(f"edge from unknown node {src!r}")
            if dst != END and dst not in known:
                raise GraphDefinitionError(f"edge {src!r} -> unknown node {dst!r}")
            targets.add(dst)
        for src, cond in self._conditional.items():
            if src != START and src not in known:
                raise GraphDefinitionError(f"conditional edge from unknown node {src!r}")
            if cond.path_map is None:
                targets.update(known | {END})  # router may return any node name; can't check statically
                continue
            for key, dst in cond.path_map.items():
                if dst != END and dst not in known:
                    raise GraphDefinitionError(f"router of {src!r} maps {key!r} -> unknown node {dst!r}")
                targets.add(dst)
        dead_ends = [n for n in known if n not in self._edges and n not in self._conditional]
        if dead_ends:
            raise GraphDefinitionError(f"nodes without outgoing edges (add an edge to END): {sorted(dead_ends)}")
        unreachable = known - targets
        if unreachable:
            raise GraphDefinitionError(f"unreachable nodes: {sorted(unreachable)}")
        for gate in (*interrupt_before, *interrupt_after):
            if gate not in known:
                raise GraphDefinitionError(f"interrupt configured for unknown node {gate!r}")
        if max_steps < 1:
            raise GraphDefinitionError("max_steps must be >= 1")
        return CompiledGraph(
            schema=self._schema,
            nodes=dict(self._nodes),
            edges=dict(self._edges),
            conditional=dict(self._conditional),
            checkpointer=checkpointer or InMemoryCheckpointer(),
            interrupt_before=frozenset(interrupt_before),
            interrupt_after=frozenset(interrupt_after),
            max_steps=max_steps,
            sleep=sleep,
        )


@dataclass(slots=True)
class CompiledGraph:
    """An executable, checkpointed state machine. Safe to share across threads."""

    schema: StateSchema
    nodes: dict[str, _NodeSpec]
    edges: dict[str, str]
    conditional: dict[str, _ConditionalEdge]
    checkpointer: Checkpointer
    interrupt_before: frozenset[str]
    interrupt_after: frozenset[str]
    max_steps: int
    sleep: Callable[[float], None] = field(default=time.sleep)

    # ------------------------------------------------------------------ API #
    def invoke(self, inputs: Mapping[str, Any], *, thread_id: str | None = None) -> RunResult:
        """Start a new run. ``thread_id`` must be fresh -- use ``resume`` to continue a run."""
        thread_id = thread_id or uuid.uuid4().hex
        if self.checkpointer.get(thread_id) is not None:
            raise ThreadExistsError(f"thread {thread_id!r} already exists; call resume() or replay()")
        values = self.schema.apply({}, inputs, node=START)
        first = self._route(START, values)
        cp = Checkpoint(
            thread_id=thread_id,
            seq=1,
            parent_id=None,
            step=0,
            values=values,
            next_node=None if first == END else first,
            status=RunStatus.COMPLETED if first == END else RunStatus.PENDING,
            source=CheckpointSource.INPUT,
            node=START,
        )
        self.checkpointer.put(cp, expected_head=None)
        logger.info("run started thread=%s entry=%s", thread_id, first)
        return self._run(cp, bypass_gate=False)

    def resume(
        self, thread_id: str, *, update: Mapping[str, Any] | None = None, as_node: str | None = None
    ) -> RunResult:
        """Continue a paused or failed run, optionally editing state first.

        If the head is ``interrupted`` (or ``failed`` while executing a node), the
        first node executed bypasses its ``interrupt_before`` gate -- calling
        ``resume`` *is* the approval to pass it. A ``pending`` head (e.g. the
        process crashed between steps) does NOT bypass: a crash must never be
        a way around an approval gate. Any later gate still halts.
        """
        head = self._head(thread_id)
        if head.status is RunStatus.COMPLETED:
            raise RunNotResumableError(f"thread {thread_id!r} already completed at {head.checkpoint_id}")
        if update is not None or as_node is not None:
            head = self.update_state(thread_id, update or {}, as_node=as_node)
        bypass = head.status in (RunStatus.INTERRUPTED, RunStatus.FAILED)
        logger.info("resuming thread=%s at node=%s from %s", thread_id, head.next_node, head.checkpoint_id)
        return self._run(head, bypass_gate=bypass)

    def update_state(
        self, thread_id: str, values: Mapping[str, Any], *, as_node: str | None = None
    ) -> Checkpoint:
        """Write an external edit as a new checkpoint (the history stays intact).

        Without ``as_node`` the run continues where it was. With ``as_node`` the
        update is treated as if that node produced it, and the next node is
        re-routed from there (e.g. "pretend the reviewer node said 'reject'").
        """
        head = self._head(thread_id)
        if as_node is not None and as_node not in self.nodes:
            raise InvalidUpdateError(f"as_node {as_node!r} is not a node of this graph")
        node_name = as_node or "__update__"
        new_values = self.schema.apply(head.values, values, node=node_name)
        if as_node is not None:
            nxt = self._route(as_node, new_values)
            next_node = None if nxt == END else nxt
            status = RunStatus.COMPLETED if next_node is None else RunStatus.PENDING
        else:
            next_node, status = head.next_node, head.status
        cp = Checkpoint(
            thread_id=thread_id,
            seq=head.seq + 1,
            parent_id=head.checkpoint_id,
            step=head.step,
            values=new_values,
            next_node=next_node,
            status=status,
            source=CheckpointSource.UPDATE,
            node=node_name,
            interrupt=head.interrupt if status is RunStatus.INTERRUPTED else None,
        )
        self.checkpointer.put(cp, expected_head=head.checkpoint_id)
        logger.info("state updated thread=%s channels=%s as_node=%s", thread_id, sorted(values), as_node)
        return cp

    def replay(self, thread_id: str, checkpoint_id: str, *, update: Mapping[str, Any] | None = None) -> RunResult:
        """Time travel: fork from a historical checkpoint and re-execute from there.

        The original branch is untouched. A ``fork`` checkpoint whose parent is
        the historical checkpoint becomes the new head, and execution continues
        from its ``next_node``. Interrupt gates are honoured (a replay from
        before an approval gate halts at the gate again). Side-effecting nodes
        re-run, which is why they must be idempotent.
        """
        base = self.checkpointer.get(thread_id, checkpoint_id)
        if base is None:
            raise ThreadNotFoundError(f"checkpoint {checkpoint_id!r} not found in thread {thread_id!r}")
        head = self._head(thread_id)
        values = self.schema.apply(base.values, update, node="__fork__") if update else dict(base.values)
        next_node = base.next_node
        fork = Checkpoint(
            thread_id=thread_id,
            seq=head.seq + 1,
            parent_id=base.checkpoint_id,
            step=base.step,
            values=values,
            next_node=next_node,
            status=RunStatus.COMPLETED if next_node is None else RunStatus.PENDING,
            source=CheckpointSource.FORK,
            node="__fork__",
        )
        self.checkpointer.put(fork, expected_head=head.checkpoint_id)
        logger.info("replaying thread=%s from %s (fork %s)", thread_id, checkpoint_id, fork.checkpoint_id)
        return self._run(fork, bypass_gate=False)

    def get_state(self, thread_id: str, checkpoint_id: str | None = None) -> Checkpoint:
        cp = self.checkpointer.get(thread_id, checkpoint_id)
        if cp is None:
            raise ThreadNotFoundError(f"no checkpoint {checkpoint_id or '(head)'} for thread {thread_id!r}")
        return cp

    def get_history(self, thread_id: str) -> list[Checkpoint]:
        history = self.checkpointer.list(thread_id)
        if not history:
            raise ThreadNotFoundError(f"thread {thread_id!r} has no history")
        return history

    def describe(self) -> list[str]:
        """Human-readable edge list (handy in logs and lab output)."""
        lines: list[str] = []
        for src, dst in self.edges.items():
            lines.append(f"{src} --> {dst}")
        for src, cond in self.conditional.items():
            if cond.path_map is None:
                lines.append(f"{src} --[{cond.router.__name__}]--> *")
            else:
                for key, dst in cond.path_map.items():
                    lines.append(f"{src} --[{key}]--> {dst}")
        for gate in sorted(self.interrupt_before):
            lines.append(f"(interrupt before {gate})")
        return lines

    # ------------------------------------------------------------ internals #
    def _head(self, thread_id: str) -> Checkpoint:
        head = self.checkpointer.get(thread_id)
        if head is None:
            raise ThreadNotFoundError(f"thread {thread_id!r} not found")
        return head

    def _route(self, source: str, values: State) -> str:
        if source in self.edges:
            return self.edges[source]
        cond = self.conditional[source]
        key = cond.router(copy.deepcopy(values))
        if cond.path_map is None:
            if key != END and key not in self.nodes:
                raise RoutingError(f"router of {source!r} returned unknown node {key!r}")
            return key
        if key not in cond.path_map:
            raise RoutingError(f"router of {source!r} returned {key!r}; expected one of {sorted(cond.path_map)}")
        return cond.path_map[key]

    def _save(self, prev: Checkpoint, **fields: Any) -> Checkpoint:
        cp = Checkpoint(thread_id=prev.thread_id, seq=prev.seq + 1, parent_id=prev.checkpoint_id, **fields)
        self.checkpointer.put(cp, expected_head=prev.checkpoint_id)
        return cp

    def _interrupt(self, prev: Checkpoint, node: str, kind: str, reason: str, payload: Mapping[str, Any]) -> RunResult:
        cp = self._save(
            prev,
            step=prev.step,
            values=prev.values,
            next_node=node,
            status=RunStatus.INTERRUPTED,
            source=CheckpointSource.INTERRUPT,
            node=node,
            interrupt={"node": node, "kind": kind, "reason": reason, "payload": dict(payload)},
        )
        logger.info("run interrupted thread=%s node=%s kind=%s", cp.thread_id, node, kind)
        return RunResult.from_checkpoint(cp)

    def _execute(self, spec: _NodeSpec, cp: Checkpoint) -> Update:
        attempt = 0
        while True:
            attempt += 1
            ctx = RunContext(cp.thread_id, spec.name, cp.step + 1, attempt, cp.checkpoint_id)
            state = copy.deepcopy(cp.values)  # nodes can't mutate persisted history by accident
            try:
                return spec.fn(state, ctx) if spec.wants_ctx else spec.fn(state)
            except NodeInterrupt:
                raise
            except spec.retry.retry_on as exc:
                if attempt >= spec.retry.max_attempts:
                    raise
                delay = spec.retry.backoff(attempt)
                logger.warning(
                    "node=%s attempt=%d/%d failed with %r; retrying in %.2fs",
                    spec.name, attempt, spec.retry.max_attempts, exc, delay,
                )
                self.sleep(delay)

    def _run(self, cp: Checkpoint, *, bypass_gate: bool) -> RunResult:
        steps = 0
        while cp.next_node is not None:
            node = cp.next_node
            # Gate check comes first: a FAILED checkpoint pointing at a gate node
            # must only ever exist if that node actually ran (i.e. was approved).
            if node in self.interrupt_before and not bypass_gate:
                return self._interrupt(cp, node, "before", f"approval required before {node!r}", {})
            bypass_gate = False
            if steps >= self.max_steps:
                msg = f"exceeded max_steps={self.max_steps} (cycle without exit?) at node {node!r}"
                self._save(
                    cp, step=cp.step, values=cp.values, next_node=node, status=RunStatus.FAILED,
                    source=CheckpointSource.ERROR, node=node, error=msg,
                )
                raise GraphRecursionError(msg)

            spec = self.nodes[node]
            try:
                update = self._execute(spec, cp)
                values = self.schema.apply(cp.values, update, node=node)
                nxt = self._route(node, values)
            except NodeInterrupt as intr:
                return self._interrupt(cp, node, "dynamic", intr.reason, intr.payload)
            except Exception as exc:
                logger.exception("node=%s failed thread=%s", node, cp.thread_id)
                self._save(
                    cp, step=cp.step, values=cp.values, next_node=node, status=RunStatus.FAILED,
                    source=CheckpointSource.ERROR, node=node, error=f"{type(exc).__name__}: {exc}",
                )
                raise NodeExecutionError(node, cp.thread_id, exc) from exc

            finished = nxt == END
            cp = self._save(
                cp,
                step=cp.step + 1,
                values=values,
                next_node=None if finished else nxt,
                status=RunStatus.COMPLETED if finished else RunStatus.PENDING,
                source=CheckpointSource.LOOP,
                node=node,
            )
            logger.debug("thread=%s step=%d node=%s -> %s", cp.thread_id, cp.step, node, nxt)
            steps += 1
            if node in self.interrupt_after and not finished:
                return self._interrupt(cp, cp.next_node or END, "after", f"review output of {node!r}", {})
        logger.info("run finished thread=%s status=%s", cp.thread_id, cp.status)
        return RunResult.from_checkpoint(cp)
