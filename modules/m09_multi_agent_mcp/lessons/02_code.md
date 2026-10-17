# Building the Hierarchical Team and the MCP Server, Block by Block

This lesson walks through the production code in `src/m09_multi_agent_mcp/`. Every code block is copied from the package, so what you read is what the tests run. The prose between blocks explains *why* each block is shaped the way it is. Treat those decisions as the transferable part.

## Module Layout and Dependency Direction

```text
src/m09_multi_agent_mcp/
  llm.py             StructuredLLM protocol, AnthropicStructuredLLM, ScriptedLLM, typed LLM errors
  messages.py        Envelope + discriminated payloads for the analytics team
  sales_db.py        seeded SQLite warehouse + ReadOnlyQueryExecutor
  team.py            MessageBus, SupervisorAgent, DataEngineerAgent, ReportWriterAgent
  repo_reader.py     root-confined, read-only repository access
  toolsuite.py       transport-agnostic tool implementations + DirectToolCaller
  mcp_server.py      MCPServer wiring (official SDK) + CLI (stdio | streamable-http)
  jsonrpc_client.py  from-scratch JSON-RPC 2.0 stdio client with wire-frame capture
  mcp_bridge.py      MCP tools -> Claude tools, manual tool-use loop, MCP connector request
  launch.py          subprocess command/env helpers for labs and tests
  offline.py         scripted stand-ins for Claude (labs + tests, no network)
  triage/            the SoftwareBugTriager swarm (Lessons 4-5)
```

Dependencies point one way: `team` → `messages`, `llm`, `sales_db`; `mcp_server` → `toolsuite` → `sales_db`, `repo_reader`. Nothing in the domain layer imports the MCP SDK *except* `toolsuite`, which uses only its `ToolError` exception type. The tools are plain methods that return Pydantic models, so the same code runs behind the MCP server, behind `DirectToolCaller` in unit tests, and could run behind a REST API tomorrow. **Keep the transport at the edge.** It's the single decision that makes every later block testable.

## The StructuredLLM Protocol and the Anthropic Implementation

Every agent depends on one tiny interface:

```python
class StructuredLLM(Protocol):
    """The only model interface agents depend on.

    ``agent`` identifies the caller; production code uses it for logging and
    per-agent configuration, scripted fakes use it to pick the right script.
    """

    def generate(self, *, agent: str, system: str, prompt: str, schema: type[T]) -> T: ...
```

Agents ask for a *Pydantic type* and get a validated instance, so they never touch SDK objects. `agent` is passed so production code can log per agent and scripted fakes can pick the right script. Use a `Protocol`, not a base class, because the fake doesn't need to inherit anything.

The production implementation:

```python
class AnthropicStructuredLLM:
    """Production :class:`StructuredLLM` backed by the official ``anthropic`` SDK.

    * ``client.beta.messages.parse(..., output_format=Schema)`` constrains decoding to
      the Pydantic schema and returns ``parsed_output``.
    * Adaptive thinking with an explicit ``effort`` (``claude-opus-5-5`` defaults to
      ``medium``; sampling parameters such as ``temperature`` are rejected by this
      model, so they are never sent).
    * Server-side refusal fallbacks (``fallbacks="default"``) are enabled by default;
      pass ``enable_fallbacks=False`` to opt out.
    """

    FALLBACK_BETA = "server-side-fallback-2026-07-01"

    def __init__(
        self,
        client: Any | None = None,
        *,
        model: str = DEFAULT_MODEL,
        effort: Effort = "medium",
        max_tokens: int = 16_000,
        enable_fallbacks: bool = True,
    ) -> None:
        if client is None:
            import anthropic  # imported lazily so offline code paths never need credentials

            client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY (or an ant auth profile)
        self._client = client
        self._model = model
        self._effort: Effort = effort
        self._max_tokens = max_tokens
        self._enable_fallbacks = enable_fallbacks

    def generate(self, *, agent: str, system: str, prompt: str, schema: type[T]) -> T:
        import anthropic

        kwargs: dict[str, Any] = {
            "model": self._model,
            "max_tokens": self._max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": prompt}],
            "output_format": schema,
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": self._effort},
        }
        if self._enable_fallbacks:
            kwargs["betas"] = [self.FALLBACK_BETA]
            kwargs["fallbacks"] = "default"
        logger.debug("llm.generate agent=%s schema=%s", agent, schema.__name__)
        try:
            response = self._client.beta.messages.parse(**kwargs)
        except anthropic.RateLimitError as exc:
            raise LLMError(f"[{agent}] rate limited by the API: {exc}") from exc
        except anthropic.BadRequestError as exc:
            raise LLMError(f"[{agent}] request rejected (400) - fix the request, do not retry: {exc}") from exc
        except anthropic.APIStatusError as exc:
            raise LLMError(f"[{agent}] API returned HTTP {exc.status_code}: {exc}") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError(f"[{agent}] could not reach the API: {exc}") from exc

        stop_reason = getattr(response, "stop_reason", None)
        if stop_reason == "refusal":
            raise LLMRefusalError(f"[{agent}] model refused the request")
        if stop_reason == "max_tokens":
            raise LLMTruncatedError(f"[{agent}] output truncated at max_tokens={self._max_tokens}")
        parsed = getattr(response, "parsed_output", None)
        if parsed is None:
            raise LLMError(f"[{agent}] response carried no parsed {schema.__name__} (stop_reason={stop_reason})")
        if not isinstance(parsed, schema):
            raise LLMError(f"[{agent}] expected {schema.__name__}, got {type(parsed).__name__}")
        return parsed
```

Design decisions, top to bottom:

- **Lazy SDK import and lazy client.** `anthropic.Anthropic()` reads `ANTHROPIC_API_KEY` (or an `ant auth` profile). Importing it inside the method keeps every offline code path free of credentials.
- **`client.beta.messages.parse(..., output_format=schema)`** constrains decoding to the schema and returns `parsed_output`. We use the beta namespace because it also carries the **server-side refusal fallback** (`fallbacks="default"` with the `server-side-fallback-2026-07-01` beta). On `claude-opus-5-5`, a safety-classifier refusal is then retried server-side on a substitute model instead of failing the agent. It's on by default and can be turned off with `enable_fallbacks=False`.
- **`thinking={"type": "adaptive"}` plus explicit `effort`.** `claude-opus-5-5` can't disable thinking, and its default effort is `medium`. We set effort explicitly so behaviour doesn't change silently if defaults move. We **never** send `temperature`/`top_p`/`top_k`: this model rejects them with a 400. `tests/test_llm.py` asserts their absence on the wire.
- **An exception chain, most specific first.** `RateLimitError` (retryable), `BadRequestError` (a bug in our request, so don't retry), other `APIStatusError`, then `APIConnectionError`. Each becomes an `LLMError` that names the agent, so the supervisor can handle model failures uniformly.
- **Check `stop_reason` before reading content.** `refusal` and `max_tokens` become typed errors (`LLMRefusalError`, `LLMTruncatedError`). A truncated JSON object must never be parsed as if it were complete.

The offline double:

```python
class ScriptedLLM:
    """Deterministic offline :class:`StructuredLLM`.

    ``script`` maps an agent name to an ordered list of steps.  A step is either a
    ready-made Pydantic instance, a callable ``prompt -> instance`` (lets a fake react
    to what it was shown), or an exception instance to raise (to simulate API errors).
    Thread-safe because the swarm supervisor runs agents on worker threads.
    """

    def __init__(self, script: Mapping[str, Sequence[ScriptStep]]) -> None:
        self._queues: dict[str, deque[ScriptStep]] = {name: deque(steps) for name, steps in script.items()}
        self._lock = threading.Lock()
        self.calls: list[LLMCall] = []

    def remaining(self, agent: str) -> int:
        with self._lock:
            return len(self._queues.get(agent, ()))

    def calls_for(self, agent: str) -> list[LLMCall]:
        with self._lock:
            return [call for call in self.calls if call.agent == agent]

    def generate(self, *, agent: str, system: str, prompt: str, schema: type[T]) -> T:
        with self._lock:
            self.calls.append(LLMCall(agent=agent, system=system, prompt=prompt, schema=schema.__name__))
            queue = self._queues.get(agent)
            if not queue:
                raise ScriptExhaustedError(f"no scripted response left for agent {agent!r}")
            step = queue.popleft()
        if isinstance(step, Exception):
            raise step
        result = step(prompt) if callable(step) and not isinstance(step, BaseModel) else step
        if not isinstance(result, schema):
            raise TypeError(f"script for {agent!r} produced {type(result).__name__}, expected {schema.__name__}")
        return result
```

A step can be a ready instance, a callable `prompt -> instance` (so a fake can react to what it was shown; the scripted report writer reads the real query results out of its prompt), or an exception to raise. The lock matters because the swarm supervisor runs agents on a worker thread. `calls` records every prompt, which is how the tests prove context isolation: the data engineer's prompts never contain the user's raw request.

## Typed Envelopes and Discriminated-Union Payloads

```python
class _Payload(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class DataRequest(_Payload):
    kind: Literal["data_request"] = "data_request"
    task_id: str
    question: str
    schema_ddl: str = Field(description="Only the context this worker needs - not the whole conversation.")


class DataFinding(_Payload):
    kind: Literal["data_finding"] = "data_finding"
    task_id: str
    question: str
    sql: str
    params: list[SqlParam]
    columns: list[str]
    rows: list[list[SqlParam]]
    truncated: bool
    attempts: int
    error: str | None = None


class ReportRequest(_Payload):
    kind: Literal["report_request"] = "report_request"
    objective: str
    findings: list[DataFinding]


class ReportResult(_Payload):
    kind: Literal["report_result"] = "report_result"
    summary: ExecutiveSummary


Payload = Annotated[DataRequest | DataFinding | ReportRequest | ReportResult, Field(discriminator="kind")]


class Envelope(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    message_id: str
    correlation_id: str
    sender: AgentRole
    recipient: AgentRole
    hop: int = Field(ge=0)
    payload: Payload


class TeamReport(BaseModel):
    request: str
    plan: DelegationPlan
    findings: list[DataFinding]
    summary: ExecutiveSummary
    transcript: list[Envelope]
```

Three choices make this the backbone of a debuggable system:

1. **`kind: Literal[...]` + `Field(discriminator="kind")`.** Pydantic picks the payload class from the tag in O(1) and reports a precise error if the tag and fields disagree. Routing code can rely on `envelope.payload.kind` or `isinstance`.
2. **`frozen=True, extra="forbid"`.** Messages are immutable facts. A worker can't mutate a request it received, and a typo'd field (`qestion=`) is a validation error, not a silently ignored attribute.
3. **Minimal context by construction.** `DataRequest` carries the question and `schema_ddl`, nothing else. This is isolated message passing from Lesson 1, enforced by the type.

The LLM-facing models live in the same file but are separate classes:

```python
class AnalysisRequest(BaseModel):
    question: str = Field(description="One precise, answerable-with-SQL business question.")
    rationale: str = Field(description="Why this question matters for the overall objective.")


class DelegationPlan(BaseModel):
    """Supervisor's decomposition of the user's request."""

    objective: str
    analyses: list[AnalysisRequest] = Field(min_length=1, max_length=5)


class SQLDraft(BaseModel):
    """Data engineer's proposed query. Values go in ``params``; ``sql`` uses ``?`` placeholders."""

    sql: str
    params: list[SqlParam] = Field(default_factory=list)
    explanation: str


class ExecutiveSummary(BaseModel):
    headline: str
    key_points: list[str] = Field(min_length=1, max_length=6)
    risks: list[str] = Field(default_factory=list, max_length=4)
    recommendation: str
```

`DelegationPlan.analyses` has `min_length=1, max_length=5`. The schema itself bounds fan-out, so a model that wants to spawn 40 sub-tasks fails validation instead of running up a bill.

## The Read-Only Query Executor

The data engineer writes SQL, and SQL from a model is untrusted input. The executor applies defence in depth:

```python
_ALLOWED_ACTIONS = frozenset(
    {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
)
_DENIED_FUNCTIONS = frozenset({"load_extension", "readfile", "writefile", "edit", "fts3_tokenizer"})


class ReadOnlyQueryExecutor:
    """Executes a single parameterized SELECT against a SQLite file, read-only."""

    def __init__(self, db_path: Path, *, max_rows: int = 200, timeout_s: float = 2.0) -> None:
        self._db_path = Path(db_path).resolve()
        if not self._db_path.is_file():
            raise FileNotFoundError(f"database not found: {self._db_path}")
        if max_rows < 1:
            raise ValueError("max_rows must be >= 1")
        self._max_rows = max_rows
        self._timeout_s = timeout_s

    @property
    def db_path(self) -> Path:
        return self._db_path

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(f"{self._db_path.as_uri()}?mode=ro", uri=True, timeout=self._timeout_s)
        conn.execute("PRAGMA query_only = ON")
        conn.set_authorizer(self._authorize)
        return conn

    @staticmethod
    def _authorize(action: int, arg1: str | None, arg2: str | None, _db: str | None, _trigger: str | None) -> int:
        if action not in _ALLOWED_ACTIONS:
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() in _DENIED_FUNCTIONS:
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    def execute(self, sql: str, params: Sequence[SqlParam] = ()) -> QueryResult:
        statement = sql.strip().rstrip(";").strip()
        if not statement:
            raise QueryRejectedError("empty SQL statement")
        if len(statement) > 10_000:
            raise QueryRejectedError("SQL statement exceeds 10,000 characters")
        conn = self._connect()
        deadline = time.monotonic() + self._timeout_s
        conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 5_000)
        started = time.perf_counter()
        try:
            cursor = conn.execute(statement, tuple(params))
            if cursor.description is None:
                raise QueryRejectedError("statement returned no result set; only SELECT queries are allowed")
            columns = [col[0] for col in cursor.description]
            fetched = cursor.fetchmany(self._max_rows + 1)
        except sqlite3.ProgrammingError as exc:
            # Subclass of DatabaseError, so it must be caught first. Raised for
            # "You can only execute one statement at a time." and parameter-count mismatches.
            raise QueryRejectedError(str(exc)) from exc
        except sqlite3.DatabaseError as exc:
            message = str(exc)
            if "interrupted" in message:
                raise QueryTimeoutError(f"query exceeded {self._timeout_s:.1f}s budget") from exc
            if "not authorized" in message or "prohibited" in message or "readonly" in message:
                raise QueryRejectedError(f"only read-only SELECT statements are allowed ({message})") from exc
            raise QueryExecutionError(message) from exc
        finally:
            conn.close()
        truncated = len(fetched) > self._max_rows
        rows = [list(row) for row in fetched[: self._max_rows]]
        elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
        logger.debug("query ok rows=%d truncated=%s elapsed_ms=%.1f", len(rows), truncated, elapsed_ms)
        return QueryResult(columns=columns, rows=rows, row_count=len(rows), truncated=truncated, elapsed_ms=elapsed_ms)
```

Walk the layers:

- **`mode=ro` URI.** The OS-level file handle can't write. Even a bug in every later layer can't corrupt the file.
- **`PRAGMA query_only = ON`.** SQLite refuses writes on this connection. It's set *before* the authorizer is installed, since the authorizer would deny the PRAGMA itself.
- **The authorizer** is an allow-list: `SELECT`, `READ`, `FUNCTION`, `RECURSIVE`. `ATTACH`, `PRAGMA`, `INSERT` and DDL all hit `SQLITE_DENY`, and dangerous functions (`load_extension`, `readfile`) are blocked by name. Prefer an allow-list over a deny-list, because new SQLite features are denied by default.
- **One statement.** `sqlite3`'s `execute()` raises `ProgrammingError: You can only execute one statement at a time`, which kills `SELECT 1; DROP TABLE orders`. Catch `ProgrammingError` **before** `DatabaseError`, because it's a subclass. That ordering bug was caught by the smoke test while this code was being written.
- **Bound parameters only.** `params` travel separately, and the test `test_injection_payload_is_inert_when_bound` passes `x' OR '1'='1` as a parameter and gets zero rows.
- **A wall-clock budget.** A progress handler fires every 5,000 VM instructions and aborts after `timeout_s`. A recursive CTE that would run forever becomes a `QueryTimeoutError`.
- **A row cap with an honest `truncated` flag.** `fetchmany(max_rows + 1)` tells you whether more rows existed without materialising them.

Errors are split into `QueryRejectedError` (policy), `QueryTimeoutError` and `QueryExecutionError` (e.g. `no such column`). The distinction matters downstream: an execution error is worth one self-correction attempt by the model, while a rejection usually means the model misunderstood its permissions.

## The Hierarchical Team: Bus, Workers and Supervisor

The bus is the only way agents communicate:

```python
class MessageBus:
    """In-process message bus with validation, a hop budget and a transcript."""

    def __init__(self, *, max_hops: int = 20) -> None:
        self._workers: dict[AgentRole, Worker] = {}
        self._max_hops = max_hops
        self.transcript: list[Envelope] = []
        self._counter = 0

    def register(self, worker: Worker) -> None:
        if worker.role in self._workers:
            raise ValueError(f"worker for {worker.role} already registered")
        self._workers[worker.role] = worker

    def next_message_id(self, correlation_id: str) -> str:
        self._counter += 1
        return f"{correlation_id}-{self._counter:03d}"

    def send(self, envelope: Envelope) -> Envelope:
        if len(self.transcript) + 2 > self._max_hops:
            raise TeamError(f"hop budget of {self._max_hops} exhausted")
        worker = self._workers.get(envelope.recipient)
        if worker is None:
            raise TeamError(f"no worker registered for {envelope.recipient}")
        self.transcript.append(envelope)
        logger.info("%s -> %s %s", envelope.sender, envelope.recipient, envelope.payload.kind)
        reply = worker.handle(envelope)
        if reply.recipient != envelope.sender or reply.correlation_id != envelope.correlation_id:
            raise TeamError(f"{worker.role} replied to the wrong party or conversation")
        self.transcript.append(reply)
        logger.info("%s -> %s %s", reply.sender, reply.recipient, reply.payload.kind)
        return reply
```

It validates that a recipient exists, enforces a **hop budget** *before* dispatch (`+ 2` accounts for the request and its reply), records both directions in the transcript, and checks that a reply goes back to the sender on the same correlation ID. A worker that answers the wrong conversation is a protocol violation, not a quirk. Message IDs are deterministic counters (`req0001-003`), so transcripts diff cleanly between runs.

The data engineer shows **bounded self-correction**:

```python
class DataEngineerAgent:
    role = AgentRole.DATA_ENGINEER

    def __init__(self, llm: StructuredLLM, executor: ReadOnlyQueryExecutor, bus: MessageBus, *, max_sql_attempts: int = 2) -> None:
        self._llm = llm
        self._executor = executor
        self._bus = bus
        self._max_attempts = max_sql_attempts

    def handle(self, envelope: Envelope) -> Envelope:
        request = envelope.payload
        if not isinstance(request, DataRequest):
            raise TeamError(f"data engineer cannot handle {request.kind}")
        feedback = ""
        draft: SQLDraft | None = None
        last_error: str | None = None
        for attempt in range(1, self._max_attempts + 1):
            prompt = f"<schema>\n{request.schema_ddl}\n</schema>\n<question>{request.question}</question>{feedback}"
            try:
                draft = self._llm.generate(agent=self.role.value, system=DATA_ENGINEER_SYSTEM, prompt=prompt, schema=SQLDraft)
            except LLMError as exc:
                last_error = f"LLM failure: {exc}"
                break
            try:
                result = self._executor.execute(draft.sql, draft.params)
            except QueryError as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                logger.warning("task %s attempt %d failed: %s", request.task_id, attempt, last_error)
                feedback = (
                    f"\n<previous_attempt>\n{draft.sql}\n</previous_attempt>\n"
                    f"<error>{last_error}</error>\nFix the query."
                )
                continue
            finding = DataFinding(
                task_id=request.task_id,
                question=request.question,
                sql=draft.sql,
                params=draft.params,
                columns=result.columns,
                rows=result.rows,
                truncated=result.truncated,
                attempts=attempt,
            )
            return _reply(self._bus, envelope, self.role, finding)
        failed = DataFinding(
            task_id=request.task_id,
            question=request.question,
            sql=draft.sql if draft else "",
            params=draft.params if draft else [],
            columns=[],
            rows=[],
            truncated=False,
            attempts=self._max_attempts,
            error=last_error,
        )
        return _reply(self._bus, envelope, self.role, failed)
```

The loop runs at most `max_sql_attempts` times. On a `QueryError` it feeds back the failed SQL and the exact error (`no such column: o.quarter`) and asks for a fix. After the budget is spent it returns a `DataFinding` with `error` set. **Failure is data, not an exception.** The supervisor and writer can then say "quarterly trend could not be determined" instead of crashing the whole report. An `LLMError` (e.g. overload) breaks out immediately, because retrying a dead API with the same prompt wastes the budget.

The writer gets a deterministic rendering of findings:

```python
def render_findings(findings: list[DataFinding]) -> str:
    """Deterministic, compact rendering of findings for the writer's prompt."""
    blocks = []
    for f in findings:
        body = {"question": f.question, "columns": f.columns, "rows": f.rows[:50], "truncated": f.truncated, "error": f.error}
        blocks.append(f'<finding task="{f.task_id}">{json.dumps(body, sort_keys=True)}</finding>')
    return "\n".join(blocks)
```

`json.dumps(..., sort_keys=True)` and a 50-row cap keep the prompt stable and bounded. Stable prompts are cacheable prompts.

The supervisor plans once, then executes deterministically:

```python
class SupervisorAgent:
    """Router/dispatcher: plans, delegates each sub-task, then hands findings to the writer."""

    role = AgentRole.SUPERVISOR

    def __init__(
        self,
        llm: StructuredLLM,
        executor: ReadOnlyQueryExecutor,
        *,
        max_hops: int = 20,
        max_sql_attempts: int = 2,
        id_factory: Callable[[], str] | None = None,
    ) -> None:
        self._llm = llm
        self._executor = executor
        self._max_hops = max_hops
        self._max_sql_attempts = max_sql_attempts
        self._ids = id_factory or self._default_ids()

    @staticmethod
    def _default_ids() -> Callable[[], str]:
        counter = iter(range(1, 1_000_000))
        return lambda: f"req{next(counter):04d}"

    def run(self, user_request: str) -> TeamReport:
        bus = MessageBus(max_hops=self._max_hops)
        bus.register(DataEngineerAgent(self._llm, self._executor, bus, max_sql_attempts=self._max_sql_attempts))
        bus.register(ReportWriterAgent(self._llm, bus))
        correlation_id = self._ids()
        schema_ddl = self._executor.schema_ddl()

        try:
            plan = self._llm.generate(
                agent=self.role.value,
                system=SUPERVISOR_SYSTEM,
                prompt=f"<schema>\n{schema_ddl}\n</schema>\n<request>{user_request}</request>",
                schema=DelegationPlan,
            )
        except LLMError as exc:
            raise TeamError(f"planning failed: {exc}") from exc

        findings: list[DataFinding] = []
        for index, analysis in enumerate(plan.analyses, start=1):
            request = Envelope(
                message_id=bus.next_message_id(correlation_id),
                correlation_id=correlation_id,
                sender=self.role,
                recipient=AgentRole.DATA_ENGINEER,
                hop=0,
                payload=DataRequest(task_id=f"t{index}", question=analysis.question, schema_ddl=schema_ddl),
            )
            reply = bus.send(request)
            if not isinstance(reply.payload, DataFinding):
                raise TeamError(f"expected data_finding, got {reply.payload.kind}")
            findings.append(reply.payload)

        if all(f.error for f in findings):
            raise TeamError("every analysis failed; refusing to write a report from no data")

        report_reply = bus.send(
            Envelope(
                message_id=bus.next_message_id(correlation_id),
                correlation_id=correlation_id,
                sender=self.role,
                recipient=AgentRole.REPORT_WRITER,
                hop=0,
                payload=ReportRequest(objective=plan.objective, findings=findings),
            )
        )
        if not isinstance(report_reply.payload, ReportResult):
            raise TeamError(f"expected report_result, got {report_reply.payload.kind}")
        return TeamReport(
            request=user_request,
            plan=plan,
            findings=findings,
            summary=report_reply.payload.summary,
            transcript=list(bus.transcript),
        )
```

Notes:

- **A new bus per run.** The transcript and hop budget are per request, so concurrent requests never share state.
- **The LLM plans; code dispatches.** The plan's analyses are iterated in order with hop-0 envelopes, so the routing is a plain `for` loop you can read.
- **A guard against writing from nothing.** If *every* analysis failed, the supervisor raises instead of asking the writer to summarise errors. A confident executive summary built on zero data is the most dangerous output this system could produce.
- **`id_factory` is injectable**, so tests get stable correlation IDs.

## The MCP Server with the Official Python SDK

The tools live in a transport-agnostic class. Here are the database and repository methods:

```python
# ------------------------------------------------------------------ database
def list_tables(self) -> DatabaseSchema:
    """List every table in the analytics database with its columns and row count."""
    return self._require_db().describe()

def query_database(self, sql: str, params: list[SqlParam] | None = None) -> QueryResult:
    """Run ONE read-only SQLite SELECT statement. Put every literal value in `params` and
    reference it with a `?` placeholder; never inline user-supplied values in `sql`.
    Results are capped at the server's max_rows (see `truncated`)."""
    try:
        return self._require_db().execute(sql, params or [])
    except QueryError as exc:
        raise ToolError(f"{type(exc).__name__}: {exc}") from exc

# ---------------------------------------------------------------- repository
def list_repo_files(self, glob: str = "**/*.py") -> FileList:
    """List files in the repository (relative POSIX paths) matching a glob such as '**/*.py'."""
    try:
        return self._require_repo().list_files(glob)
    except RepoAccessError as exc:
        raise ToolError(str(exc)) from exc

def read_repo_file(self, path: str, start_line: int = 1, end_line: int | None = None) -> FileSlice:
    """Read a UTF-8 text file from the repository. `path` is relative to the repository
    root; lines are 1-based and inclusive. `numbered` carries line-numbered text."""
    try:
        return self._require_repo().read_file(path, start_line, end_line)
    except RepoAccessError as exc:
        raise ToolError(str(exc)) from exc

def search_repo(self, pattern: str, glob: str = "**/*.py", regex: bool = False) -> SearchResult:
    """Search repository files for a literal string (or a Python regex when regex=true)."""
    try:
        return self._require_repo().search(pattern, glob, regex=regex)
```

The **docstring is the tool description** the model reads, and the **type hints are the input schema**. `query_database`'s docstring tells the model to use `?` placeholders, which is prompt engineering placed where every MCP host will pick it up. Anticipated failures raise `ToolError`. The SDK turns that into `isError: true` with our message, so the model can self-correct. Any *other* exception is masked as `Error executing tool X`, and the traceback goes to the server log.

Because each method returns a Pydantic model, the SDK publishes an `outputSchema` at `tools/list` and returns `structuredContent` at `tools/call`. Programmatic clients (our agents) read the structured JSON; models read the text rendering.

Server wiring:

```python
def build_server(config: ToolSuiteConfig) -> MCPServer:
    """Create the MCP server and register only the tools whose backing resource exists."""
    suite = ToolSuite(config)
    server: MCPServer = MCPServer(SERVER_NAME, version=SERVER_VERSION, instructions=INSTRUCTIONS, log_level="WARNING")

    server.add_tool(suite.system_diagnostics, title="System diagnostics", annotations=_READ_ONLY)
    server.add_tool(suite.disk_usage, title="Disk usage", annotations=_READ_ONLY)
    if config.db_path is not None:
        server.add_tool(suite.list_tables, title="List database tables", annotations=_READ_ONLY)
        server.add_tool(suite.query_database, title="Read-only SQL query", annotations=_READ_ONLY)
    if config.repo_root is not None:
        server.add_tool(suite.list_repo_files, title="List repository files", annotations=_READ_ONLY)
        server.add_tool(suite.read_repo_file, title="Read repository file", annotations=_READ_ONLY)
        server.add_tool(suite.search_repo, title="Search repository", annotations=_READ_ONLY)

    @server.resource("diag://health", name="health", mime_type="application/json")
    def health() -> str:
        """Server health: which backends are configured and which tools are enabled."""
        return suite.health().model_dump_json(indent=2)

    if config.db_path is not None:

        @server.resource("db://schema", name="database_schema", mime_type="text/plain")
        def database_schema() -> str:
            """CREATE TABLE statements for the analytics database (for prompt context)."""
            return suite._require_db().schema_ddl()

    @server.prompt(name="triage_bug", title="Triage a bug report")
    def triage_bug(issue_text: str) -> str:
        """A reusable prompt template that turns an issue body into a triage request."""
        return (
            "You are a senior engineer triaging a production bug.\n"
            "1. Extract the exception type, message and the innermost frame that belongs to this repository.\n"
            "2. Use search_repo / read_repo_file to read that code.\n"
            "3. Explain the root cause in two sentences and name the file and line.\n\n"
            f"<issue>\n{issue_text}\n</issue>"
        )

    logger.info("built %s with tools=%s", SERVER_NAME, json.dumps(suite.enabled_tools()))
    return server
```

- **mcp 2.x API.** `FastMCP` was renamed `MCPServer` (`from mcp.server.mcpserver import MCPServer`). Importing `mcp.server.fastmcp` on 2.x raises a pointed error. Read the installed SDK's source when versions move; don't code from memory.
- **Register only what is backed.** No `--db`, no SQL tools. A tool the server can't serve is an invitation for the model to waste turns.
- **`ToolAnnotations(readOnlyHint=True, ...)`** tells hosts these tools are safe to auto-approve. Remember that these are hints: our server *also* enforces read-only mode in the executor.
- **Resources and a prompt.** `db://schema` lets a host preload schema context; `triage_bug` publishes a reusable triage workflow.

The entry point:

```python
def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    # stderr only: stdout is the JSON-RPC channel for the stdio transport.
    logging.basicConfig(stream=sys.stderr, level=args.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.seed_db:
        if args.db is None:
            logger.error("--seed-db requires --db")
            return 2
        seed_database(args.db)
    if args.db is not None and not args.db.is_file():
        logger.error("database %s does not exist (pass --seed-db to create the demo database)", args.db)
        return 2
    if args.repo_root is not None and not args.repo_root.is_dir():
        logger.error("repository root %s is not a directory", args.repo_root)
        return 2
    server = build_server(ToolSuiteConfig(db_path=args.db, repo_root=args.repo_root, max_rows=args.max_rows))
    if args.transport == "stdio":
        server.run("stdio")
    else:
        if args.host not in {"127.0.0.1", "localhost", "::1"}:
            logger.warning("binding MCP over HTTP to %s: put it behind TLS + authentication", args.host)
        server.run("streamable-http", host=args.host, port=args.port, streamable_http_path="/mcp")
    return 0
```

The one line that matters most in any stdio server is `logging.basicConfig(stream=sys.stderr, ...)`. **stdout is the protocol channel.** Startup errors return exit code 2 *without* writing to stdout (`test_server_refuses_to_start_without_database` asserts `proc.stdout == ""`). The same binary serves Streamable HTTP with `--transport streamable-http`, and binding to a non-loopback address logs a warning, because an unauthenticated remote MCP server is an open door.

## A From-Scratch JSON-RPC 2.0 stdio Client

The official `mcp.Client` is what you ship. This client exists so you can *see* the protocol. Every frame is captured:

```python
@dataclass(frozen=True)
class WireFrame:
    """One JSON-RPC message as it crossed the pipe."""

    direction: Literal["->", "<-"]
    message: dict[str, Any]

    @property
    def kind(self) -> str:
        if "method" in self.message:
            return "request" if "id" in self.message else "notification"
        return "error" if "error" in self.message else "result"

    def render(self, max_chars: int | None = 240) -> str:
        text = json.dumps(self.message, separators=(",", ":"), sort_keys=False)
        if max_chars is not None and len(text) > max_chars:
            text = f"{text[:max_chars]}...(+{len(text) - max_chars} chars)"
        return f"{self.direction} {text}"
```

The process layer starts two daemon reader threads:

```python
def _read_stdout(self) -> None:
    assert self._proc is not None and self._proc.stdout is not None
    for line in self._proc.stdout:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            # A non-JSON line on stdout is a server bug (usually a stray print()).
            logger.error("server wrote non-JSON to stdout: %r", line[:200])
            continue
        if not isinstance(message, dict):
            logger.error("ignoring non-object JSON-RPC frame: %r", line[:200])
            continue
        self._record("<-", message)
        self._inbox.put(message)
    self._inbox.put(None)  # EOF sentinel: the server closed stdout / exited
```

```python
def _read_stderr(self) -> None:
    assert self._proc is not None and self._proc.stderr is not None
    for line in self._proc.stderr:  # drain continuously or the child blocks on a full pipe
        self.stderr_tail.append(line.rstrip())
```

stdout lines are parsed and queued, and EOF pushes a `None` sentinel so a waiting request fails fast with the server's last stderr lines instead of hanging. stderr is **drained continuously**: a child that fills a 64 KB pipe buffer blocks forever on its next log write, which is a classic subprocess deadlock.

The request/response core:

```python
def request(self, method: str, params: Mapping[str, Any] | None = None, *, timeout_s: float | None = None) -> Any:
    request_id = next(self._ids)
    message: dict[str, Any] = {"jsonrpc": JSONRPC_VERSION, "id": request_id, "method": method}
    if params is not None:
        message["params"] = dict(params)
    self._send(message)
    deadline = time.monotonic() + (timeout_s or self.request_timeout_s)
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            # Tell the server we gave up so it can stop work (spec: notifications/cancelled).
            self.notify("notifications/cancelled", {"requestId": request_id, "reason": "client timeout"})
            raise MCPClientError(f"timed out after {timeout_s or self.request_timeout_s:.1f}s waiting for {method}")
        try:
            incoming = self._inbox.get(timeout=remaining)
        except queue.Empty:
            continue
        if incoming is None:
            raise MCPClientError(f"server exited while waiting for {method}; stderr: {list(self.stderr_tail)[-5:]}")
        if "method" in incoming:
            self._handle_server_message(incoming)
            continue
        if incoming.get("id") != request_id:
            logger.warning("dropping response for unknown id %r", incoming.get("id"))
            continue
        if "error" in incoming:
            err = incoming["error"]
            raise JsonRpcError(int(err.get("code", INTERNAL_ERROR)), str(err.get("message", "")), err.get("data"))
        return incoming.get("result")
```

```python
def _handle_server_message(self, message: dict[str, Any]) -> None:
    """Server->client traffic: notifications are stored; requests must be answered."""
    if "id" not in message:
        self.notifications.append(message)
        return
    if message["method"] == "ping":
        self._send({"jsonrpc": JSONRPC_VERSION, "id": message["id"], "result": {}})
        return
    self._send(
        {
            "jsonrpc": JSONRPC_VERSION,
            "id": message["id"],
            "error": {"code": METHOD_NOT_FOUND, "message": f"client does not support {message['method']}"},
        }
    )
```

- **Monotonically increasing integer IDs.** The response is matched by `id`. Anything else that arrives meanwhile is either a server-initiated message (handled) or a stray response (logged and dropped).
- **Timeouts send `notifications/cancelled`**, which is the spec's way to tell the server to stop working on a request the client abandoned.
- **Server-to-client requests must be answered.** We answer `ping` and reply `-32601 Method not found` to anything else (sampling, elicitation) rather than leaving the server waiting.
- **Errors keep their type.** A JSON-RPC `error` becomes `JsonRpcError(code, message, data)`, and a tool's `isError: true` becomes `ToolExecutionError` in `call_tool_structured`. Callers can tell "the protocol failed" from "the tool said no".

The lifecycle:

```python
def initialize(self, protocol_version: str = DEFAULT_PROTOCOL_VERSION) -> InitializeOutcome:
    result = self.request(
        "initialize",
        {
            "protocolVersion": protocol_version,
            "capabilities": {},
            "clientInfo": {"name": self.client_name, "version": self.client_version},
        },
    )
    negotiated = result.get("protocolVersion")
    if negotiated not in SUPPORTED_PROTOCOL_VERSIONS:
        self.close()
        raise MCPClientError(f"server negotiated unsupported protocol version {negotiated!r}")
    info = result.get("serverInfo", {})
    self.server = InitializeOutcome(
        protocol_version=negotiated,
        server_name=str(info.get("name", "")),
        server_version=str(info.get("version", "")),
        capabilities=dict(result.get("capabilities", {})),
        instructions=result.get("instructions"),
    )
    self.notify("notifications/initialized")
    return self.server
```

`initialize`, check the negotiated version against what we support, *then* send `notifications/initialized`. A client that skips that notification is talking to a server that hasn't finished its handshake. Some servers tolerate it; spec-compliant ones may not. `close()` follows the spec's stdio shutdown order: close stdin, wait, SIGTERM, SIGKILL.

## Bridging MCP Tools into Claude's Tool-Use Loop

MCP tool listings map almost one-to-one onto Claude tool definitions:

```python
def mcp_tools_to_claude(tools: Sequence[Mapping[str, Any]], *, server: str = "") -> list[BridgedTool]:
    """Convert ``tools/list`` entries into Claude tool definitions.

    ``server`` namespaces the Claude-facing name (``ops__query_database``) so multiple
    MCP servers can be mounted without collisions; the mapping back is kept on
    :class:`BridgedTool`.
    """
    bridged: list[BridgedTool] = []
    seen: set[str] = set()
    for tool in tools:
        mcp_name = str(tool["name"])
        claude_name = _claude_safe_name(server, mcp_name)
        if not CLAUDE_TOOL_NAME.match(claude_name):
            raise ValueError(f"cannot derive a valid Claude tool name from {mcp_name!r}")
        if claude_name in seen:
            raise ValueError(f"duplicate tool name after namespacing: {claude_name}")
        seen.add(claude_name)
        description = str(tool.get("description") or tool.get("title") or mcp_name)
        annotations = tool.get("annotations") or {}
        if annotations.get("readOnlyHint"):
            description += " (read-only)"
        definition = {"name": claude_name, "description": description, "input_schema": _clean_schema(tool.get("inputSchema"))}
        bridged.append(BridgedTool(claude_name=claude_name, mcp_name=mcp_name, server=server, definition=definition))
    return bridged
```

Claude tool names must match `^[a-zA-Z0-9_-]{1,64}$`, while MCP names may contain dots. We **namespace** (`ops__query_database`) so two servers can both expose `search`, and keep the mapping back to the MCP name on `BridgedTool`. We don't set `strict: true` on bridged tools: strict mode requires `additionalProperties: false` and every property in `required`, which arbitrary MCP schemas with optional arguments don't satisfy. Use strict on tools whose schemas you control.

The loop:

```python
class ClaudeMCPToolLoop:
    """Manual agentic loop: Claude decides, the MCP server executes, repeat until ``end_turn``."""

    def __init__(
        self,
        messages_api: MessagesAPI,
        caller: ToolCaller,
        tools: Sequence[BridgedTool],
        *,
        model: str = DEFAULT_MODEL,
        effort: Effort = "medium",
        max_tokens: int = 16_000,
        max_turns: int = 8,
        system: str = "You are an operations assistant. Use the tools to answer; never guess numbers.",
        request_extras: Mapping[str, Any] | None = None,
    ) -> None:
        self._api = messages_api
        self._caller = caller
        self._tools = {tool.claude_name: tool for tool in tools}
        self._model = model
        self._effort: Effort = effort
        self._max_tokens = max_tokens
        self._max_turns = max_turns
        self._system = system
        # e.g. {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"} for live calls
        self._extras = dict(request_extras or {})

    def run(self, user_prompt: str) -> LoopResult:
        messages: list[dict[str, Any]] = [{"role": "user", "content": user_prompt}]
        invocations: list[ToolInvocation] = []
        for turn in range(1, self._max_turns + 1):
            response = self._api.create(
                model=self._model,
                max_tokens=self._max_tokens,
                system=self._system,
                messages=messages,
                tools=[tool.definition for tool in self._tools.values()],
                tool_choice={"type": "auto"},  # forced "any"/"tool" is rejected on claude-opus-5-5
                thinking={"type": "adaptive"},
                output_config={"effort": self._effort},
                **self._extras,
            )
            stop_reason = response.stop_reason
            if stop_reason == "refusal":
                raise LLMRefusalError("model refused during the MCP tool loop")
            if stop_reason == "max_tokens":
                raise LLMTruncatedError("model hit max_tokens during the MCP tool loop")
            # Append the assistant turn verbatim (thinking blocks included) - never rebuild it.
            messages.append({"role": "assistant", "content": response.content})
            if stop_reason == "pause_turn":
                continue
            tool_uses = [block for block in response.content if block.type == "tool_use"]
            if stop_reason != "tool_use" or not tool_uses:
                text = "".join(block.text for block in response.content if block.type == "text")
                return LoopResult(final_text=text, turns=turn, invocations=invocations, stop_reason=str(stop_reason))
            results: list[dict[str, Any]] = []
            for block in tool_uses:  # every tool_result goes back in ONE user message
                results.append(self._execute(block.id, block.name, dict(block.input), invocations))
            messages.append({"role": "user", "content": results})
        raise LLMError(f"tool loop did not finish within {self._max_turns} turns")

    def _execute(self, tool_use_id: str, name: str, arguments: dict[str, Any], log: list[ToolInvocation]) -> dict[str, Any]:
        bridged = self._tools.get(name)
        if bridged is None:
            log.append(ToolInvocation(claude_name=name, mcp_name="?", arguments=arguments, is_error=True))
            return {"type": "tool_result", "tool_use_id": tool_use_id, "is_error": True, "content": f"unknown tool {name!r}"}
        try:
            result = self._caller.call_tool(bridged.mcp_name, arguments)
        except Exception as exc:  # transport failure: report to the model instead of crashing the loop
            logger.warning("MCP call %s failed: %s", bridged.mcp_name, exc)
            result = {"content": [{"type": "text", "text": f"tool transport error: {exc}"}], "isError": True}
        tool_result = mcp_result_to_tool_result(tool_use_id, result)
        log.append(ToolInvocation(claude_name=name, mcp_name=bridged.mcp_name, arguments=arguments, is_error=tool_result["is_error"]))
        return tool_result
```

The rules this loop encodes, each of which is a real bug when violated:

- **`tool_choice={"type": "auto"}`.** Forced `any`/`tool` returns a 400 on `claude-opus-5-5`. Steer with the system prompt instead.
- **Append `response.content` verbatim** as the assistant turn, thinking blocks included. Rebuilding it from text breaks the conversation.
- **Execute every `tool_use` block and return all `tool_result` blocks in ONE user message.** Splitting them teaches the model to stop calling tools in parallel.
- **Report failures to the model.** An unknown tool name or a transport error becomes an `is_error` tool result, so the model can recover. Only refusal and truncation abort the loop, as typed errors.
- **`max_turns`** bounds the loop: the same deadlock thinking as the supervisor.
- **`request_extras`** carries live-only options (the refusal-fallback beta) without polluting offline tests.

Finally, the alternative where Anthropic runs the MCP client for you:

```python
def build_mcp_connector_request(
    *,
    server_url: str,
    server_name: str,
    prompt: str,
    authorization_token: str | None = None,
    allowed_tools: Sequence[str] | None = None,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 16_000,
) -> dict[str, Any]:
    """Keyword arguments for ``client.beta.messages.create`` using the API's MCP connector.

    With the connector, Anthropic's servers act as the MCP client: they connect to a
    *remote* (public HTTPS, Streamable HTTP) MCP server, list its tools and run them
    inside a single API call.  It needs BOTH halves: an ``mcp_servers`` entry and a
    matching ``mcp_toolset`` in ``tools``.  A local stdio server cannot be reached this
    way - use :class:`ClaudeMCPToolLoop` (or the SDK's ``anthropic.lib.tools.mcp``
    helpers) for those.
    """
    if not server_url.startswith("https://"):
        raise ValueError("the MCP connector only reaches servers over public HTTPS URLs")
    server: dict[str, Any] = {"type": "url", "url": server_url, "name": server_name}
    if authorization_token:
        server["authorization_token"] = authorization_token
    toolset: dict[str, Any] = {"type": "mcp_toolset", "mcp_server_name": server_name}
    if allowed_tools is not None:
        toolset["default_config"] = {"enabled": False}
        toolset["configs"] = {name: {"enabled": True} for name in allowed_tools}
    return {
        "model": model,
        "max_tokens": max_tokens,
        "betas": [MCP_CONNECTOR_BETA],
        "mcp_servers": [server],
        "tools": [toolset],
        "messages": [{"role": "user", "content": prompt}],
    }
```

The connector needs **both halves**: the `mcp_servers` entry *and* the `mcp_toolset` tool, plus the `mcp-client-2025-11-20` beta. It only reaches public HTTPS servers, which is why the function refuses `http://localhost`. Use the connector for remote SaaS servers and the client-side loop for local or private ones.
