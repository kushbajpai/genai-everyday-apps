# Building a Checkpointed Graph Engine in Pure Python

This lesson walks through `src/m08_graph_orchestration/`, a complete state-graph engine of roughly 1,000 lines with comments. Every block below is the real code from the package. The prose explains *why* each piece looks the way it does, because the design decisions are what carry over to LangGraph, Temporal, Step Functions or whatever orchestrator your company uses.

## Package Layout and Design Goals

```text
src/m08_graph_orchestration/
  errors.py        exception hierarchy (GraphError and friends, TransientError marker)
  state.py         reducers + StateSchema (TypedDict introspection, validated partial updates)
  checkpoint.py    Checkpoint model, Checkpointer protocol, InMemory + SQLite backends
  graph.py         StateGraph builder, CompiledGraph runtime, interrupts, replay, retries
  llm.py           StructuredLLM protocol, Anthropic adapter (messages.parse), ScriptedLLM fake
  migration.py     HITL lab workflow: plan -> risk -> approval gate -> apply -> verify
  refund/          capstone: CustomerRefundGraph (models, triage, repository, payments, notify)
```

Four goals drove every decision:

1. **Deterministic, inspectable control flow.** Routers are pure functions over state. All I/O happens in nodes, and every node result is checkpointed.
2. **Durability by default.** Each step writes an immutable snapshot, and resuming is just "load the head and continue".
3. **Fail loudly at the source.** Bad topology fails at `compile()`. A bad update fails at the node that produced it. An unexpected router key fails with `RoutingError` instead of falling through.
4. **Testability without the network.** Nodes depend on protocols (`StructuredLLM`, `PaymentGateway`, `OrderRepository`), so tests inject deterministic fakes.

The engine runs **one node per step**. LangGraph runs a Pregel-style loop in which several nodes can execute in the same super-step. That's more powerful, and also harder to reason about while you learn. Everything else (reducers, checkpoints, interrupts, replay) maps one-to-one.

## State Schemas and Reducers in Code

Reducers are plain functions with the contract `reducer(current, update) -> new`. The rule that matters most is *never mutate `current`*: checkpoints hold references to earlier values, and an in-place `append` would rewrite history.

```python
def replace(current: Any, update: Any) -> Any:  # noqa: ARG001 - signature is the contract
    """Last write wins. The default reducer for un-annotated channels."""
    return update


def append_list(current: list[Any] | None, update: Any) -> list[Any]:
    """Append an item (or extend with a list of items). Never mutates ``current``."""
    base = list(current) if current else []
    if isinstance(update, list):
        return base + update
    return base + [update]


def merge_dict(current: Mapping[str, Any] | None, update: Mapping[str, Any] | None) -> dict[str, Any]:
    """Shallow-merge ``update`` into ``current``. ``None`` update is a no-op."""
    base = dict(current) if current else {}
    if update is None:
        return base
    if not isinstance(update, Mapping):
        raise TypeError(f"merge_dict expects a mapping, got {type(update).__name__}")
    base.update(update)
    return base


def add_int(current: int | None, update: int) -> int:
    """Integer counter. Use for attempt counters that drive loop exits."""
    if not isinstance(update, int) or isinstance(update, bool):
        raise TypeError(f"add_int expects int, got {type(update).__name__}")
    return (current or 0) + update
```

`add_int` rejects `bool` explicitly because `isinstance(True, int)` is `True` in Python. A node that writes `{"attempts": True}` is a bug, and it should fail instead of silently counting 1.

`StateSchema` introspects the `TypedDict` once, at graph construction, with `get_type_hints(include_extras=True)`. Without `include_extras`, the `Annotated` metadata that carries the reducer is stripped. A channel without a reducer defaults to `replace`.

```python
class StateSchema:
    """Introspects a ``TypedDict`` once and applies validated partial updates."""

    def __init__(self, schema: type) -> None:
        try:
            hints = get_type_hints(schema, include_extras=True)
        except Exception as exc:  # unresolved forward refs etc.
            raise GraphDefinitionError(f"cannot introspect state schema {schema!r}: {exc}") from exc
        if not hints:
            raise GraphDefinitionError(f"state schema {schema!r} declares no channels")
        self.schema = schema
        self.channels: dict[str, Channel] = {}
        for name, hint in hints.items():
            reducer: Reducer = replace
            if get_origin(hint) is Annotated:
                reducers = [m for m in get_args(hint)[1:] if callable(m)]
                if len(reducers) > 1:
                    raise GraphDefinitionError(f"channel {name!r} declares more than one reducer")
                if reducers:
                    reducer = reducers[0]
            self.channels[name] = Channel(name=name, reducer=reducer)

    def apply(self, state: Mapping[str, Any], update: Mapping[str, Any] | None, *, node: str) -> dict[str, Any]:
        """Return a *new* state dict with ``update`` folded in via each channel's reducer.

        Raises :class:`InvalidUpdateError` for unknown channels, non-mapping
        updates, reducer type errors, or values that are not JSON-serializable
        (they could not be checkpointed, so we fail at the source node instead
        of at persistence time with a confusing stack trace).
        """
        if update is None:
            return dict(state)
        if not isinstance(update, Mapping):
            raise InvalidUpdateError(f"node {node!r} returned {type(update).__name__}, expected a mapping or None")
        unknown = set(update) - set(self.channels)
        if unknown:
            raise InvalidUpdateError(f"node {node!r} wrote unknown channel(s): {sorted(unknown)}")
        try:
            json.dumps(update, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise InvalidUpdateError(f"node {node!r} returned a non-JSON-serializable update: {exc}") from exc

        new_state = dict(state)
        for key, value in update.items():
            channel = self.channels[key]
            try:
                new_state[key] = channel.reducer(state.get(key), value)
            except (TypeError, ValueError) as exc:
                raise InvalidUpdateError(f"reducer for channel {key!r} rejected update from {node!r}: {exc}") from exc
        logger.debug("node=%s updated channels=%s", node, sorted(update))
        return new_state
```

Design decisions in `apply`:

- **Unknown channels are errors.** A typo like `{"decison": "approved"}` would otherwise create a ghost key and the router would keep reading the stale `decision`. Catching it at write time saves an afternoon.
- **JSON validation up front.** We'll serialize state into SQLite after every step. Checking `json.dumps(update)` here means a `datetime` or a Pydantic object leaking into state fails *in the node that returned it*, with the node's name in the message. `allow_nan=False` blocks `NaN`, which JSON doesn't support and some parsers reject.
- **Copy-on-write.** `new_state = dict(state)` and then reducer outputs. The previous state object is never touched.

## The Graph Builder and Compile-Time Validation

The builder records nodes, static edges and conditional edges. Two choices matter here.

```python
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
```

`RunContext` is the second, optional node parameter. The most important field is `thread_id`, the stable run id that nodes use to derive idempotency keys. `RetryPolicy` retries only exceptions listed in `retry_on`, by default the `TransientError` marker class. Retrying a `KeyError` three times with exponential backoff only makes a bug take longer to show up. `NodeInterrupt` is control flow, not an error. It carries a reason and a payload, such as the question to show a reviewer.

```python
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
```

**One exit per node** (`_check_single_exit`) is the key structural constraint. A node with two static edges would be ambiguous in a single-path engine. Branching therefore has to go through *one* conditional edge whose router picks among named targets. That keeps the graph drawable and each routing decision explainable.

`add_node` inspects the function signature once (`_accepts_context`) so nodes can be written as `def node(state)` or `def node(state, ctx)`. The check runs at registration, not on every call.

```python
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
```

Compile-time validation catches the topology bugs that otherwise show up at 2 a.m.:

| Check | Bug it prevents |
|---|---|
| entry point exists | graph that silently does nothing |
| every edge target exists | `KeyError` in production on a rare branch |
| every node has an exit | run stuck "pending" forever |
| every node reachable | dead code you think is running (e.g. a fraud check) |
| interrupt nodes exist | a typo in `interrupt_before=["human_aproval"]` that removes your approval gate |

The last row is a security check. A misspelled gate name would otherwise compile into a graph with *no* approval step. The tuple conversion at the top exists because `interrupt_before` can be any iterable. A generator would be exhausted after the validation loop, and the frozenset would come out empty, which is the same silent gate removal.

`sleep` is injected so tests can verify the backoff schedule (`[0.1, 0.2]`) without actually sleeping.

## The Execution Loop

`_run` is the heart of the engine. Read it as "load head, run next node, fold, route, save, repeat".

```python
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
```

Walk through the ordering, because each line is load-bearing:

1. **Gate check before anything else.** If `next_node` is in `interrupt_before` and we aren't in the single bypass granted by `resume`, write an `interrupt` checkpoint and *return*. No thread blocks. The run is now a row in SQLite.
2. **Recursion backstop after the gate.** If the step budget is exhausted, persist a `failed` checkpoint and raise `GraphRecursionError`. The gate comes first so a `failed` checkpoint pointing at a gate node can only exist if that node actually ran, which matters because `resume` on a failed head bypasses the gate.
3. **Execute, fold and route inside one `try`.** An invalid update or an unmapped router key is treated as a node failure. The run gets a `failed` checkpoint with the error, and `NodeExecutionError` carries `node`, `thread_id` and `cause`.
4. **`NodeInterrupt` is caught separately.** The node's partial work is discarded, and the `interrupt` checkpoint keeps the *pre-node* values, so on resume the node starts clean.
5. **Save after routing.** The checkpoint stores both the new values and the already-computed `next_node`. Resume never has to re-run a router, so changing a router's code doesn't change where a paused run continues.

Every `_save` passes `expected_head=prev.checkpoint_id`, which turns each step into a compare-and-swap (more on that below).

`_execute` and `_route` complete the loop:

```python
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
```

Two small details matter. `copy.deepcopy(cp.values)` gives each node a private copy, and the test `test_nodes_cannot_mutate_persisted_state` proves that a node calling `state["log"].append(...)` can't corrupt history. Routers also get a deep copy, since they're user code too. `except NodeInterrupt: raise` comes *before* the retry clause so a subclassing accident can never cause an interrupt to be retried.

## The SQLite Checkpointer and Optimistic Concurrency

The checkpoint model is a frozen dataclass with a deterministic, readable id, `<thread>:<seq>` (for example `r-big:0005`), so lab output and log lines are easy to correlate.

```python
class RunStatus(StrEnum):
    """Status of the run *as of* a checkpoint. The head's status is the run's status."""

    PENDING = "pending"  # more nodes to execute
    INTERRUPTED = "interrupted"  # halted at a gate, waiting for an external decision
    COMPLETED = "completed"  # reached END
    FAILED = "failed"  # a node raised; next_node is the node to retry


class CheckpointSource(StrEnum):
    """Why a checkpoint was written -- makes the history self-explanatory."""

    INPUT = "input"  # initial state from invoke()
    LOOP = "loop"  # a node finished
    INTERRUPT = "interrupt"  # the engine halted before/inside a node
    UPDATE = "update"  # external state edit (human decision, correction)
    FORK = "fork"  # time-travel replay branched from an older checkpoint
    ERROR = "error"  # a node failed


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


def make_checkpoint_id(thread_id: str, seq: int) -> str:
    """Deterministic, human-readable id: ``<thread>:<seq>`` (e.g. ``run-42:0003``)."""
    return f"{thread_id}:{seq:04d}"


@dataclass(frozen=True, slots=True)
class Checkpoint:
    """Immutable snapshot of a run after one step."""

    thread_id: str
    seq: int
    parent_id: str | None
    step: int
    values: dict[str, Any]
    next_node: str | None
    status: RunStatus
    source: CheckpointSource
    node: str | None = None
    interrupt: dict[str, Any] | None = None
    error: str | None = None
    created_at: str = field(default_factory=utc_now)

    @property
    def checkpoint_id(self) -> str:
        return make_checkpoint_id(self.thread_id, self.seq)
```

`CheckpointSource` costs one column and makes history self-explanatory. "Who wrote checkpoint 0006?" gets the answer `update`, meaning a human decision, not a node.

The storage contract is a `Protocol` with four methods. The important one is `put(..., expected_head=...)`:

```python
class Checkpointer(Protocol):
    """Storage contract. Implementations must be safe across processes if they persist."""

    def put(self, checkpoint: Checkpoint, *, expected_head: str | None) -> None:
        """Append ``checkpoint``; fail if the thread head is not ``expected_head``."""
        ...

    def get(self, thread_id: str, checkpoint_id: str | None = None) -> Checkpoint | None:
        """Return a specific checkpoint, or the thread head when ``checkpoint_id`` is None."""
        ...

    def list(self, thread_id: str, *, limit: int | None = None) -> list[Checkpoint]:
        """Return the thread's checkpoints, newest first."""
        ...

    def threads(self) -> list[str]:
        """Return all thread ids, most recently updated first."""
        ...
```

```python
_DDL = """
CREATE TABLE IF NOT EXISTS checkpoints (
    checkpoint_id  TEXT PRIMARY KEY,
    thread_id      TEXT    NOT NULL,
    seq            INTEGER NOT NULL,
    parent_id      TEXT,
    step           INTEGER NOT NULL,
    status         TEXT    NOT NULL,
    source         TEXT    NOT NULL,
    node           TEXT,
    next_node      TEXT,
    values_json    TEXT    NOT NULL,
    interrupt_json TEXT,
    error          TEXT,
    created_at     TEXT    NOT NULL,
    schema_version INTEGER NOT NULL,
    UNIQUE (thread_id, seq)
);
CREATE INDEX IF NOT EXISTS ix_checkpoints_thread_seq ON checkpoints (thread_id, seq DESC);
"""
```

The table stores full snapshots as JSON (`values_json`) plus queryable columns for operational queries such as "all interrupted runs" or "all runs failed at `execute_payment`". `UNIQUE (thread_id, seq)` is a second line of defense under the application-level head check. `schema_version` lets a future engine refuse, or migrate, checkpoints it doesn't understand.

```python
class SqliteCheckpointer:
    """Durable checkpointer backed by a single SQLite file.

    * WAL journal mode so readers (dashboards, ``status`` CLI) never block the writer.
    * ``BEGIN IMMEDIATE`` around the head check + insert, so the optimistic
      concurrency check is atomic *across processes*, not just threads.
    * ``UNIQUE(thread_id, seq)`` as a second line of defence.
    """

    def __init__(self, path: str | Path, *, timeout_s: float = 30.0) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        try:
            self._conn = sqlite3.connect(
                self.path, timeout=timeout_s, isolation_level=None, check_same_thread=False
            )
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.executescript(_DDL)
        except sqlite3.Error as exc:
            raise CheckpointError(f"cannot open checkpoint database {self.path!r}: {exc}") from exc

    # -- lifecycle ---------------------------------------------------------- #
    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            try:
                self._conn.execute("BEGIN IMMEDIATE")
            except sqlite3.Error as exc:
                raise CheckpointError(f"cannot start transaction: {exc}") from exc
            try:
                yield self._conn
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            else:
                self._conn.execute("COMMIT")

    # -- Checkpointer protocol --------------------------------------------- #
    def put(self, checkpoint: Checkpoint, *, expected_head: str | None) -> None:
        try:
            values_json = json.dumps(checkpoint.values, sort_keys=True, allow_nan=False)
            interrupt_json = json.dumps(checkpoint.interrupt) if checkpoint.interrupt is not None else None
        except (TypeError, ValueError) as exc:
            raise CheckpointError(f"checkpoint {checkpoint.checkpoint_id} is not serializable: {exc}") from exc
        try:
            with self._tx() as conn:
                row = conn.execute(
                    "SELECT checkpoint_id FROM checkpoints WHERE thread_id = ? ORDER BY seq DESC LIMIT 1",
                    (checkpoint.thread_id,),
                ).fetchone()
                head = row["checkpoint_id"] if row else None
                if head != expected_head:
                    raise ConcurrentUpdateError(
                        f"thread {checkpoint.thread_id!r} head is {head!r}, expected {expected_head!r}"
                    )
                conn.execute(
                    """INSERT INTO checkpoints (checkpoint_id, thread_id, seq, parent_id, step, status, source,
                           node, next_node, values_json, interrupt_json, error, created_at, schema_version)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        checkpoint.checkpoint_id,
                        checkpoint.thread_id,
                        checkpoint.seq,
                        checkpoint.parent_id,
                        checkpoint.step,
                        checkpoint.status.value,
                        checkpoint.source.value,
                        checkpoint.node,
                        checkpoint.next_node,
                        values_json,
                        interrupt_json,
                        checkpoint.error,
                        checkpoint.created_at,
                        SCHEMA_VERSION,
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise ConcurrentUpdateError(f"duplicate checkpoint {checkpoint.checkpoint_id}: {exc}") from exc
        except sqlite3.Error as exc:
            raise CheckpointError(f"failed to write checkpoint {checkpoint.checkpoint_id}: {exc}") from exc
        logger.debug("checkpoint written id=%s status=%s", checkpoint.checkpoint_id, checkpoint.status)
```

Production details worth copying:

- **`isolation_level=None` + explicit `BEGIN IMMEDIATE`.** Python's `sqlite3` module otherwise opens transactions implicitly, and `BEGIN DEFERRED` only takes the write lock at the first write. Two processes could then both read the same head and both decide they're allowed to insert. `IMMEDIATE` takes the reserved lock *before* the `SELECT`, which makes the head check and the insert atomic across processes.
- **WAL mode.** Readers (the `status` and `history` commands, an approvals dashboard) never block the writer.
- **`sort_keys=True`** gives stable JSON, so diffs between two snapshots are meaningful.
- **Errors are wrapped** in `CheckpointError` / `ConcurrentUpdateError`. Callers handle engine errors, not `sqlite3` internals, and can swap in a Postgres backend without changing their `except` clauses.

`test_checkpointer_optimistic_concurrency` runs against both backends. Two writers expect head `t:0001`, the first wins, and the second gets `ConcurrentUpdateError`. That's the "two approvers click at once" race.

## Interrupts, Resume and State Editing

`invoke` starts a run, `resume` continues one, and `update_state` edits one. All three funnel into `_run`.

```python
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
```

The bypass rule is the subtle part. Calling `resume` on an **interrupted** head *is* the approval to pass the gate, so the first node runs even though it's in `interrupt_before`. A **pending** head pointing at a gate means the process crashed between "previous node finished" and "interrupt written". Resuming that head must halt at the gate again. `test_pending_head_does_not_bypass_gate` reconstructs exactly that crash and asserts the run re-interrupts. A **failed** head bypasses because a failed checkpoint at a gate can only exist if the gate node had already been allowed to run.

```python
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
```

`update_state` never mutates history. It appends an `update` checkpoint through the same reducers nodes use, so an approval's `audit_log` entry *appends*. Without `as_node`, the run's position is unchanged: an interrupted run stays interrupted, with its interrupt payload, until someone resumes it. With `as_node`, the update is treated as that node's output and re-routed. The refund tests use that to simulate an operator forcing a run toward the payment node, and then prove that the payment node's own guard refuses.

## Time-Travel Replay

```python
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
```

A replay writes a `fork` checkpoint whose `parent_id` is the historical checkpoint, *not* the current head. History becomes a tree, and the original branch stays byte-for-byte intact (`test_replay_forks_from_historical_checkpoint_without_touching_original`). The fork's `seq` is still `head.seq + 1` and it's written with `expected_head=head`, so "latest" stays well-defined and replay is serialized against concurrent resumes.

`bypass_gate=False` is deliberate. Replaying from before an approval gate halts at the gate again, so time travel can't be used to skip an approval.

## LLM Classifier Nodes Behind a Protocol

Nodes never import `anthropic`. They depend on a one-method protocol:

```python
class StructuredLLM(Protocol):
    """Anything that can turn (system, user) into a validated Pydantic object."""

    def parse(self, *, system: str, user: str, schema: type[T], max_tokens: int = 1024) -> T: ...


class AnthropicStructuredLLM:
    """``StructuredLLM`` backed by ``client.messages.parse`` (structured outputs).

    Notes for ``claude-opus-5-5``:
    * no ``temperature``/``top_p``/``top_k`` (the API rejects them) -- determinism
      comes from the schema and the prompt, and classification is validated anyway;
    * depth is controlled with ``output_config={"effort": ...}``; classifiers
      are cheap, latency-sensitive calls so we default to ``"low"``.
    """

    def __init__(
        self,
        client: Any | None = None,
        *,
        model: str = DEFAULT_MODEL,
        effort: Effort = "low",
        timeout_s: float = 60.0,
    ) -> None:
        if client is None:
            import anthropic  # imported lazily so offline users never need credentials

            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise LLMError("ANTHROPIC_API_KEY is not set; use an offline fake or export the key")
            client = anthropic.Anthropic(max_retries=2, timeout=timeout_s)
        self._client = client
        self._model = model
        self._effort = effort

    def parse(self, *, system: str, user: str, schema: type[T], max_tokens: int = 1024) -> T:
        import anthropic

        try:
            response = self._client.messages.parse(
                model=self._model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_format=schema,
                output_config={"effort": self._effort},
            )
        except (anthropic.RateLimitError, anthropic.APITimeoutError, anthropic.APIConnectionError) as exc:
            raise TransientLLMError(f"transient Anthropic error: {exc}") from exc
        except anthropic.APIStatusError as exc:
            if exc.status_code >= 500:
                raise TransientLLMError(f"Anthropic server error {exc.status_code}: {exc}") from exc
            raise LLMError(f"Anthropic request rejected ({exc.status_code}): {exc}") from exc

        usage = getattr(response, "usage", None)
        if usage is not None:
            cost = usage.input_tokens * INPUT_USD_PER_MTOK / 1e6 + usage.output_tokens * OUTPUT_USD_PER_MTOK / 1e6
            logger.info(
                "llm schema=%s in=%d out=%d cost=$%.5f stop=%s",
                schema.__name__, usage.input_tokens, usage.output_tokens, cost, response.stop_reason,
            )
        if response.stop_reason == "refusal":
            raise LLMRefusalError(f"model refused to produce {schema.__name__}")
        if response.stop_reason == "max_tokens":
            raise LLMTruncatedError(f"output for {schema.__name__} truncated at max_tokens={max_tokens}")
        parsed = response.parsed_output
        if parsed is None:
            raise LLMError(f"no parsed {schema.__name__} in response (stop_reason={response.stop_reason})")
        if not isinstance(parsed, schema):
            parsed = schema.model_validate(parsed)
        return parsed
```

What the adapter gets right for `claude-opus-5-5`:

- **Structured outputs via `messages.parse(output_format=Model)`.** The SDK converts the Pydantic model to a JSON schema, decoding is constrained to it, and `response.parsed_output` returns a validated instance.
- **No sampling parameters.** `temperature`, `top_p` and `top_k` are rejected (400) on this model. Depth is controlled with `output_config={"effort": ...}`, and the SDK merges our `effort` with the format it derives from `output_format`. Classifiers use `"low"`: they're latency-sensitive and the schema does most of the work.
- **`stop_reason` before content.** `refusal` raises `LLMRefusalError` (don't retry the same prompt; escalate). `max_tokens` raises `LLMTruncatedError` (the JSON is incomplete). A missing `parsed_output` is an `LLMError`.
- **Error taxonomy maps to retry policy.** Rate limits, timeouts, connection errors and 5xx become `TransientLLMError`, a `TransientError`, so the node's `RetryPolicy` retries them. 4xx errors are permanent.
- **Cost logging** at $4 / $20 per million input/output tokens, from `response.usage`.

The fake used throughout the tests:

```python
class ScriptedLLM:
    """Deterministic fake: returns queued responses (or raises queued exceptions) in order.

    Responses may also be callables ``(user_prompt) -> BaseModel`` for
    prompt-dependent behaviour. Every call is recorded in ``calls`` so tests
    can assert on prompts (e.g. "the reviewer's feedback reached the planner").
    """

    def __init__(self, responses: Iterable[BaseModel | Exception | Callable[[str], BaseModel]]) -> None:
        self._queue: deque[BaseModel | Exception | Callable[[str], BaseModel]] = deque(responses)
        self.calls: list[LLMCall] = []

    def parse(self, *, system: str, user: str, schema: type[T], max_tokens: int = 1024) -> T:
        self.calls.append(LLMCall(system, user, schema))
        if not self._queue:
            raise LLMError(f"ScriptedLLM exhausted (requested {schema.__name__})")
        item = self._queue.popleft()
        if isinstance(item, Exception):
            raise item
        result = item(user) if callable(item) and not isinstance(item, BaseModel) else item
        if not isinstance(result, schema):
            raise LLMError(f"ScriptedLLM returned {type(result).__name__}, caller expected {schema.__name__}")
        return result
```

`ScriptedLLM` can queue *exceptions*, which is how the tests drive the refusal path. It also records every call so tests can assert on prompts, for example that customer text is wrapped in `<customer_message>` delimiters.

The triage classifier puts **deterministic guardrails** after the model:

```python
class TriageClassifier:
    """Wraps any :class:`StructuredLLM` with the triage prompt and post-validation."""

    def __init__(self, llm: StructuredLLM, *, min_confidence: float = 0.6) -> None:
        self._llm = llm
        self._min_confidence = min_confidence

    def classify(self, message: str) -> TriageResult:
        result = self._llm.parse(
            system=TRIAGE_SYSTEM_PROMPT,
            user=f"<customer_message>\n{message}\n</customer_message>",
            schema=TriageResult,
            max_tokens=512,
        )
        # Guardrail: the model may "helpfully" invent an order id. Only accept ids
        # that literally appear in the customer's message.
        if result.order_id and result.order_id.upper() not in message.upper():
            logger.warning("triage invented order_id=%s; discarding", result.order_id)
            result = result.model_copy(update={"order_id": None})
        if result.order_id:
            result = result.model_copy(update={"order_id": result.order_id.upper()})
        # Low-confidence refund classifications are downgraded so a human agent picks them up.
        if result.intent is Intent.REFUND_REQUEST and result.confidence < self._min_confidence:
            logger.info("triage confidence %.2f below %.2f; downgrading to OTHER", result.confidence, self._min_confidence)
            result = result.model_copy(
                update={"intent": Intent.OTHER, "reason": f"low confidence refund ({result.confidence:.2f})"}
            )
        return result
```

Discarding an `order_id` that doesn't appear in the message is a cheap, complete defense against hallucinated identifiers. Downgrading a low-confidence `refund_request` to `other` sends ambiguous cases to a human agent instead of letting them reach the payment path.

## Conditional Routing on LLM Classifications

Routers read the validated classification the triage node wrote to state:

```python
def route_after_triage(state: RefundState) -> str:
    triage = state["triage"]
    if triage["intent"] == Intent.OTHER:
        return "respond"
    if not triage.get("order_id"):
        return "respond"
    return "lookup"
```

Wiring the full graph is declarative. Read it next to the ASCII diagram in the theory lesson:

```python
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
```

Notice the per-node retry policies. I/O nodes (triage, payment, notify) retry transient errors with backoff. `lookup_order` retries `RepositoryError`. `evaluate_policy` and `human_approval` are pure functions and never retry. A pure function that fails once will fail every time.

The migration graph adds a **cycle**: `await_approval --revise--> plan_migration`. It's bounded by the `plan_attempts: Annotated[int, add_int]` counter that the router reads, with `max_steps=30` as the mechanical backstop. Its risk node also shows the *defense-in-depth* routing pattern, where deterministic SQL rules can force the gate and the model can only add caution:

```python
    def assess_risk(state: MigrationState) -> dict[str, Any]:
        plan = MigrationPlan.model_validate(state["plan"])
        findings = analyze_sql(plan.statements)
        try:
            llm_risk = planner.assess(plan, findings)
        except LLMError as exc:  # fail closed: no assessment == high risk
            llm_risk = RiskAssessment(level="high", reasons=[f"risk model unavailable: {exc}"])
        level = "high" if findings or llm_risk.level == "high" else "low"
        return {
            "static_findings": findings,
            "risk": {"level": level, "llm_level": llm_risk.level, "reasons": llm_risk.reasons},
            "audit_log": _audit("assess_risk", level, static=len(findings), llm=llm_risk.level),
        }

    def route_after_risk(state: MigrationState) -> str:
        return "needs_approval" if state["risk"]["level"] == "high" else "auto_apply"
```

If the risk model is down, the node *fails closed*: no assessment means high risk, which means a human looks at it.

## The Same Graph in LangGraph

LangGraph (`pip install langgraph`) implements the same concepts with a more capable runtime. Here is the refund approval core from `labs/langgraph_equivalent.py`:

```python
class State(TypedDict, total=False):
    order_id: str
    amount_cents: int
    decision: str
    payment_id: str
    audit_log: Annotated[list[str], operator.add]  # reducer, same idea as our append_list
```

```python
def human_approval(state: State) -> dict[str, Any]:
    # interrupt() raises on first execution; on resume it returns the Command(resume=...) value.
    answer = interrupt({"question": "approve refund?", "amount_cents": state["amount_cents"]})
    decision = "human_approved" if answer["approved"] else "human_rejected"
    return {"decision": decision, "audit_log": [f"human:{decision}:{answer['reviewer']}"]}
```

```python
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
```

```python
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
```

Concept map:

| Our engine | LangGraph |
|---|---|
| `Annotated[list, append_list]` | `Annotated[list, operator.add]` (any binary reducer) |
| `add_conditional_edges(src, router, path_map)` | same signature; a list of targets also works |
| `compile(interrupt_before=[...])` | same, plus the dynamic `interrupt(value)` function |
| `raise NodeInterrupt(...)` + `resume(update=...)` | `interrupt(payload)` returns `Command(resume=...)`'s value |
| `update_state(thread, values, as_node=...)` | `app.update_state(config, values, as_node=...)` |
| `get_history(thread)` | `app.get_state_history(config)` (`StateSnapshot`s) |
| `replay(thread, checkpoint_id)` | `app.invoke(None, snapshot.config)` (fork from that checkpoint) |
| `SqliteCheckpointer` | `SqliteSaver` / `PostgresSaver` (`langgraph-checkpoint-*` packages) |
| `RunContext.thread_id` | `config["configurable"]["thread_id"]` (type the param as `RunnableConfig`) |

Running the lab prints:

```text
paused: True  next=('human_approval',)  payload={'question': 'approve refund?', 'amount_cents': 18900}
final decision: human_approved
audit log: ['policy:pending_human', 'human:human_approved:alice', 'payment:ok', 'notify:human_approved']
checkpoints in history: 6; ledger entries after replay: 1
```

When to use which: use LangGraph when you need parallel branches, streaming of intermediate tokens and node events, subgraphs, or the hosted platform. Write your own (or keep this one) when the workflow is small, the dependency surface must be minimal, or you need to reason precisely about every write, as in regulated payment flows. Either way, the hard parts are the same and they're yours to get right: idempotent side effects, gate security, and checkpoint schema evolution. The framework doesn't do them for you.
