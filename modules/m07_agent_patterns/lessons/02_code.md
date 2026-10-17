# Building a Self-Reflecting Code Generator

This lesson walks through `src/m07_agent_patterns/codegen/` and `llm.py` block by block. Every snippet is the real code from the package. The goal is to understand *why* each block looks the way it does, so you can reuse the decisions in your own agents rather than copy the code.

## Architecture and Package Layout

```text
src/m07_agent_patterns/
  llm.py                 StructuredLLM protocol, AnthropicStructuredLLM, ScriptedLLM, error taxonomy
  codegen/
    models.py            Typed contracts: CodePlan, CodeDraft, CheckReport, RevisionFeedback, ReflectionResult
    agents.py            PlannerAgent, CoderAgent (prompt construction + post-validation)
    static_checks.py     AST policy visitor + ruff integration (never executes code)
    sandbox.py           SubprocessSandbox: timeout, rlimits, scrubbed env, network isolation
    critic.py            CodeCritic: static -> lint -> sandboxed pytest -> feedback (LLM or rules)
    loop.py              ReflectionLoop: bounded plan -> code -> critique -> reflect cycle
    problems.py          AlgorithmProblem definitions with trusted acceptance tests
    offline.py           Scripted planner/coder answers for the offline lab
```

Dependencies point in one direction: `loop -> agents, critic -> static_checks, sandbox -> models -> pydantic`. Nothing in `codegen` imports `anthropic`. Only `llm.AnthropicStructuredLLM` does, lazily, inside its methods. That is why the whole test suite runs without the SDK being configured and without network access.

The data flow is a chain of typed objects:

```text
AlgorithmProblem --Planner--> CodePlan --Coder--> CodeDraft --Critic--> Critique{CheckReport, RevisionFeedback}
                                   ^                                               |
                                   +------------- verbal memory + evidence --------+
```

## The StructuredLLM Protocol and Anthropic Adapter

Every role calls a model through one method. The protocol is deliberately tiny:

```python
class StructuredLLM(Protocol):
    """The only surface agents depend on."""

    def generate(self, *, role: str, system: str, prompt: str, output_model: type[T]) -> T:
        """Return an instance of ``output_model`` produced for ``role``."""
        ...
```

Design decisions:

- **`output_model: type[T]` returns `T`.** The caller states the schema, and the type checker knows the return type. No role ever handles raw text.
- **`role` is part of the call.** It costs nothing in the protocol and enables per-role effort settings, per-role cost accounting (`UsageLedger`), and per-role scripted queues in tests.
- **It is a `Protocol`, not a base class.** Any object with a matching `generate` works, whether that is a fake, a caching wrapper or a different provider, with no inheritance needed.

The production adapter wraps `client.messages.parse`:

```python
class AnthropicStructuredLLM:
    """Structured outputs over the Anthropic Messages API.

    Notes on ``claude-opus-5-5`` that shape this adapter:

    * ``temperature``/``top_p``/``top_k`` are rejected, so none are sent.
    * Reasoning depth is controlled with ``output_config={"effort": ...}``;
      ``messages.parse`` merges the JSON-schema ``format`` into that dict.
    * ``stop_reason`` is checked *before* trusting ``parsed_output``.
    """

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        max_tokens: int = 16_000,
        default_effort: Effort = "medium",
        effort_by_role: Mapping[str, Effort] | None = None,
        adaptive_thinking: bool = True,
        client: Any | None = None,
        max_retries: int = 3,
        timeout_s: float = 180.0,
    ) -> None:
        if client is None:
            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise LLMError("ANTHROPIC_API_KEY is not set; use --mode offline or export a key.")
            import anthropic

            client = anthropic.Anthropic(max_retries=max_retries, timeout=timeout_s)
        self._client = client
        self._model = model
        self._max_tokens = max_tokens
        self._default_effort: Effort = default_effort
        self._effort_by_role: dict[str, Effort] = dict(effort_by_role or {})
        self._adaptive_thinking = adaptive_thinking
        self.usage = UsageLedger()

    def generate(self, *, role: str, system: str, prompt: str, output_model: type[T]) -> T:
        import anthropic

        effort = self._effort_by_role.get(role, self._default_effort)
        kwargs: dict[str, Any] = {
            "model": self._model,
            "max_tokens": self._max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": prompt}],
            "output_format": output_model,
            "output_config": {"effort": effort},
        }
        if self._adaptive_thinking:
            kwargs["thinking"] = {"type": "adaptive"}

        logger.debug("LLM call role=%s model=%s effort=%s schema=%s", role, self._model, effort, output_model.__name__)
        try:
            response = self._client.messages.parse(**kwargs)
        except ValidationError as exc:
            raise LLMOutputError(f"[{role}] response failed {output_model.__name__} validation: {exc}") from exc
        except anthropic.APIStatusError as exc:
            raise LLMTransportError(f"[{role}] HTTP {exc.status_code}: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMTransportError(f"[{role}] connection failure: {exc}") from exc

        usage = getattr(response, "usage", None)
        if usage is not None:
            self.usage.record(role, int(usage.input_tokens), int(usage.output_tokens))

        if response.stop_reason == "refusal":
            raise LLMRefusalError(f"[{role}] model refused the request")
        if response.stop_reason == "max_tokens":
            raise LLMTruncatedError(f"[{role}] output truncated at max_tokens={self._max_tokens}")

        parsed = response.parsed_output
        if parsed is None:
            raise LLMOutputError(f"[{role}] no parsed {output_model.__name__} in response")
        if not isinstance(parsed, output_model):
            try:
                parsed = output_model.model_validate(parsed)
            except ValidationError as exc:
                raise LLMOutputError(f"[{role}] {exc}") from exc
        return parsed
```

What each block is for:

- **No sampling parameters.** `claude-opus-5-5` rejects `temperature`, `top_p` and `top_k` with HTTP 400, so the adapter never sends them. Reasoning depth is set with `output_config={"effort": ...}` instead, per role: the lab gives the coder `"high"` and leaves everyone else on `"medium"`. `messages.parse` merges the JSON-schema `format` derived from the Pydantic model into that same `output_config` dict.
- **Adaptive thinking** (`thinking={"type": "adaptive"}`) lets the model decide how much to think. That suits a planner well and costs little on easy calls.
- **Error taxonomy.** SDK exceptions become `LLMTransportError`, Pydantic failures become `LLMOutputError`, and so on. Agents catch the base `LLMError` and degrade (deterministic critic feedback, extractive analyst, etc.) without knowing about HTTP.
- **`stop_reason` is checked before content.** A `max_tokens` stop means the JSON is truncated. Parsing it might even "succeed" on a prefix, so it is rejected explicitly. A `refusal` is surfaced as its own error type so callers can tell it apart from a bug.
- **Retries live in the SDK** (`max_retries`). Do not stack a second retry loop on top; that multiplies latency on outages.

The fake that makes everything testable:

```python
class ScriptedLLM:
    """Deterministic fake: one FIFO queue of responses per role.

    A queue item can be a ready model instance, an exception to raise
    (e.g. ``LLMTransportError`` to exercise degradation paths), or a callable
    that builds the response from the request (useful for assertions on the
    prompt content).
    """

    def __init__(self, script: Mapping[str, Sequence[Responder]]) -> None:
        self._queues: dict[str, deque[Responder]] = {role: deque(items) for role, items in script.items()}
        self.calls: list[ScriptedRequest] = []

    def generate(self, *, role: str, system: str, prompt: str, output_model: type[T]) -> T:
        request = ScriptedRequest(role=role, system=system, prompt=prompt, output_model=output_model)
        self.calls.append(request)
        queue = self._queues.get(role)
        if not queue:
            raise ScriptExhaustedError(f"no scripted response left for role {role!r}")
        item = queue.popleft()
        if isinstance(item, BaseException):
            raise item
        result = item if isinstance(item, BaseModel) else item(request)
        if not isinstance(result, output_model):
            raise TypeError(
                f"script for role {role!r} returned {type(result).__name__}, expected {output_model.__name__}"
            )
        return result.model_copy(deep=True)

    def remaining(self) -> dict[str, int]:
        return {role: len(queue) for role, queue in self._queues.items()}

    def calls_for(self, role: str) -> list[ScriptedRequest]:
        return [call for call in self.calls if call.role == role]
```

- **Per-role FIFO queues** keep tests readable: you script "the coder says A, then B" without caring how planner and coder calls interleave.
- **A queue item may be an exception**, so a test can exercise "the coder's second call fails with a 529" in one line.
- **Callable responders** let a test build the answer from the prompt, or assert on the prompt.
- **`ScriptExhaustedError` is deliberately not an `LLMError`.** Agents degrade gracefully on `LLMError`. If running out of script were an `LLMError`, a mis-written test would silently take a fallback path and pass for the wrong reason.

## Typed Contracts Between Roles

The schemas are the interfaces between agents. Here are the planner's output models:

```python
class FunctionExample(BaseModel):
    """A concrete I/O example. JSON strings keep the schema provider-friendly."""

    args_json: str = Field(description='JSON array of positional args, e.g. "[[1, 2, 3], 2]"')
    expected_json: str | None = Field(default=None, description="JSON of the return value; null when raises is set")
    raises: str | None = Field(default=None, description="Builtin exception name expected, e.g. ValueError")

    @model_validator(mode="after")
    def _check(self) -> FunctionExample:
        args = json.loads(self.args_json)
        if not isinstance(args, list):
            raise ValueError("args_json must decode to a JSON array")
        if (self.expected_json is None) == (self.raises is None):
            raise ValueError("exactly one of expected_json / raises must be set")
        if self.expected_json is not None:
            json.loads(self.expected_json)
        if self.raises is not None and not self.raises.isidentifier():
            raise ValueError(f"raises must be an exception class name, got {self.raises!r}")
        return self


class FunctionSpec(BaseModel):
    name: str = Field(pattern=IDENTIFIER_PATTERN)
    signature: str = Field(description="Full typed signature, e.g. 'def f(xs: list[int], k: int) -> list[int]'")
    purpose: str
    requirements: list[str] = Field(min_length=1)
    edge_cases: list[str] = Field(default_factory=list)
    examples: list[FunctionExample] = Field(default_factory=list)

    @field_validator("signature")
    @classmethod
    def _signature_names_function(cls, value: str) -> str:
        if not value.strip().startswith("def "):
            raise ValueError("signature must start with 'def '")
        return value.strip()


class CodePlan(BaseModel):
    summary: str
    functions: list[FunctionSpec] = Field(min_length=1, max_length=8)
    algorithm_notes: str = Field(description="Chosen approach and target complexity")
```

- **Examples are JSON strings** (`args_json`, `expected_json`) rather than `Any`. Arbitrary-JSON fields make poor structured-output schemas, and strings round-trip exactly. The validator still checks that they decode, that args form an array, and that exactly one of `expected_json`/`raises` is set. An ambiguous example is rejected at the schema boundary, not discovered later as a broken generated test.
- **`signature` must start with `def `**, because the critic parses it with `ast` to check the arity of the generated function.

The critic's report models carry the numbers the loop decides on:

```python
class CheckReport(BaseModel):
    syntax_ok: bool
    static_findings: list[StaticFinding] = Field(default_factory=list)
    lint_backend: Literal["ruff", "ast-only"]
    tests: TestRunReport

    @property
    def blocking_findings(self) -> list[StaticFinding]:
        return [f for f in self.static_findings if f.severity is Severity.ERROR]

    @property
    def score(self) -> float:
        """0..1 progress signal used for best-so-far tracking."""
        if not self.syntax_ok or self.blocking_findings:
            return 0.0
        if self.tests.total == 0:
            return 0.0
        return round(self.tests.passed / self.tests.total, 4)
```

`score` is a *progress signal*, not a pass criterion. Blocked or unparsable code scores 0. Otherwise the score is the fraction of tests that passed. The loop uses it to pick the best attempt when nothing passes.

```python
class RevisionFeedback(BaseModel):
    """What the critic LLM (or the deterministic fallback) tells the coder."""

    root_cause: str
    revision_instructions: list[str] = Field(min_length=1)
    reflection: str = Field(description="One-sentence lesson to remember across iterations")
```

`reflection` is defined as one sentence for verbal memory. `revision_instructions` apply to the next draft only. Keeping them apart stops the memory from growing into a transcript.

## The Planner Agent

```python
class PlannerAgent:
    def __init__(self, llm: StructuredLLM, *, max_attempts: int = 2) -> None:
        self.llm = llm
        self.max_attempts = max_attempts

    def plan(self, problem: AlgorithmProblem) -> CodePlan:
        correction = ""
        for attempt in range(1, self.max_attempts + 1):
            prompt = "\n\n".join(
                [
                    f"## Problem `{problem.name}`\n{problem.statement}",
                    "## Required entrypoints (must appear in the plan with these exact names)\n"
                    + ", ".join(problem.entrypoints),
                    *([correction] if correction else []),
                ]
            )
            plan = self.llm.generate(role="planner", system=PLANNER_SYSTEM, prompt=prompt, output_model=CodePlan)
            missing = set(problem.entrypoints) - {f.name for f in plan.functions}
            if not missing:
                logger.info("plan accepted on attempt %d: %s", attempt, [f.name for f in plan.functions])
                return plan
            logger.warning("plan attempt %d missing entrypoints %s", attempt, sorted(missing))
            correction = f"## Correction\nYour previous plan omitted required functions: {sorted(missing)}."
        raise PlanningError(f"planner omitted entrypoints after {self.max_attempts} attempts")
```

- **Post-validation in code.** The schema guarantees *shape*; it cannot guarantee that the plan names the required entrypoints. That check is three lines of Python, and when it fails the planner gets a precise correction rather than a generic retry.
- **Bounded attempts** (`max_attempts=2`), then a typed `PlanningError` that the loop converts into `StopReason.LLM_FAILURE`.
- **Prompts are built with `"\n\n".join([...])` rather than `textwrap.dedent`.** This came from a real bug found while building the module: dedent stops working as soon as an interpolated value contains unindented lines (a correction message, line-numbered code, JSON), and every `## heading` ends up indented. The tests `test_*_prompts_keep_headings_at_line_start` guard against a regression.

## The Coder Agent and Verbal Memory Prompting

```python
class CoderAgent:
    def __init__(self, llm: StructuredLLM) -> None:
        self.llm = llm

    def build_prompt(
        self,
        problem: AlgorithmProblem,
        plan: CodePlan,
        previous_code: str | None,
        critique: Critique | None,
        reflections: Sequence[str],
    ) -> str:
        sections = [
            f"## Problem `{problem.name}`\n{problem.statement}",
            f"## Plan\n{plan.model_dump_json(indent=2)}",
        ]
        if reflections:
            sections.append(
                "## Lessons from earlier attempts (verbal memory)\n" + "\n".join(f"- {r}" for r in reflections)
            )
        if previous_code is not None and critique is not None and critique.feedback is not None:
            failures = "\n".join(
                f"- {f.test_name} [{f.kind}] {f.message}\n{textwrap.indent(f.traceback_tail, '    ')}"
                for f in critique.report.tests.failures[:8]
            )
            static = "\n".join(
                f"- {f.code} line {f.line}: {f.message} ({f.severity})" for f in critique.report.static_findings[:12]
            )
            sections += [
                f"## Your previous solution.py\n{numbered(previous_code)}",
                f"## Critic diagnosis\nRoot cause: {critique.feedback.root_cause}\n"
                + "\n".join(f"{i}. {step}" for i, step in enumerate(critique.feedback.revision_instructions, 1)),
                f"## Raw evidence\nTests: {critique.report.tests.passed} passed, "
                f"{critique.report.tests.failed} failed, {critique.report.tests.errors} errors, "
                f"timed_out={critique.report.tests.timed_out}\n{failures or '- (no test failures)'}\n"
                f"Static findings:\n{static or '- none'}",
            ]
        return "\n\n".join(sections)

    def write(
        self,
        problem: AlgorithmProblem,
        plan: CodePlan,
        *,
        previous_code: str | None = None,
        critique: Critique | None = None,
        reflections: Sequence[str] = (),
    ) -> CodeDraft:
        prompt = self.build_prompt(problem, plan, previous_code, critique, reflections)
        draft = self.llm.generate(role="coder", system=CODER_SYSTEM, prompt=prompt, output_model=CodeDraft)
        code = strip_markdown_fences(draft.module_code)
        if not code.strip():
            raise LLMOutputError("coder returned an empty module")
        if not code.endswith("\n"):
            code += "\n"
        return draft.model_copy(update={"module_code": code})
```

The prompt is assembled from up to six sections, each with one job:

| Section | Present when | Purpose |
|---|---|---|
| Problem | always | The task |
| Plan | always | The spec: signatures, requirements, examples |
| Lessons (verbal memory) | after iteration 1 | Persistent one-sentence lessons (last N) |
| Previous solution.py (line-numbered) | after iteration 1 | Line numbers make "line 10" in feedback actionable |
| Critic diagnosis | after iteration 1 | Root cause + ordered instructions |
| Raw evidence | after iteration 1 | Failing test names, kinds, messages, traceback tails, static findings |

The coder sees the critic's *interpretation* and the *evidence* side by side, which is the defence against a wrong diagnosis. It never sees the acceptance test *source*, which is the defence against special-casing test inputs.

`strip_markdown_fences` handles a common real-world failure: the model wraps code in a fenced code block despite being told not to. Cleaning it in code is cheaper than spending an iteration on a syntax error.

## Static Analysis with the AST

`ast.parse` builds a syntax tree without executing anything, so all of this runs safely in-process. The policy visitor uses an **allowlist** for imports, which is far safer than a denylist because you cannot list every dangerous module:

```python
    def _check_module(self, module: str, line: int) -> None:
        root = module.split(".")[0]
        if root not in self.allowed_imports:
            self.findings.append(
                _finding("AST010", f"import of '{module}' is not on the allowlist", line, Severity.ERROR)
            )

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._check_module(alias.name, node.lineno)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level:
            self.findings.append(_finding("AST010", "relative imports are not allowed", node.lineno, Severity.ERROR))
        elif node.module:
            self._check_module(node.module, node.lineno)
        self.generic_visit(node)

    # -- dangerous calls / attributes -------------------------------------
    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
            self.findings.append(
                _finding("AST011", f"call to forbidden builtin '{node.func.id}()'", node.lineno, Severity.ERROR)
            )
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in FORBIDDEN_ATTRIBUTES:
            self.findings.append(
                _finding("AST012", f"access to introspection attribute '{node.attr}'", node.lineno, Severity.ERROR)
            )
        self.generic_visit(node)
```

The entry point combines the policy findings with the contract checks taken from the plan:

```python
def analyze_source(
    source: str,
    *,
    required_functions: Iterable[str] = (),
    planned_signatures: Mapping[str, str] | None = None,
    allowed_imports: frozenset[str] = DEFAULT_ALLOWED_IMPORTS,
) -> tuple[bool, list[StaticFinding]]:
    """Return ``(syntax_ok, findings)`` for ``source`` without executing it."""
    try:
        tree = ast.parse(source, filename="solution.py")
    except SyntaxError as exc:
        return False, [_finding("AST001", f"SyntaxError: {exc.msg}", exc.lineno, Severity.ERROR)]

    visitor = _PolicyVisitor(allowed_imports)
    visitor.visit(tree)
    findings = visitor.findings + _toplevel_side_effects(tree)

    defined = {node.name: node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    for name in required_functions:
        if name not in defined:
            findings.append(
                _finding("AST020", f"required top-level function '{name}' is missing", None, Severity.ERROR)
            )

    for name, signature in (planned_signatures or {}).items():
        planned = parse_signature(signature)
        actual = defined.get(name)
        if planned is None or actual is None:
            continue
        expected_params, actual_params = _positional_params(planned), _positional_params(actual)
        if len(expected_params) != len(actual_params):
            findings.append(
                _finding(
                    "AST021",
                    f"'{name}' takes {len(actual_params)} positional params {actual_params}, "
                    f"plan specifies {len(expected_params)} {expected_params}",
                    actual.lineno,
                    Severity.ERROR,
                )
            )
    findings.sort(key=lambda f: (f.line or 0, f.code))
    return True, findings
```

- **Severity drives control flow.** `ERROR` findings (syntax, disallowed imports or calls, missing function, arity mismatch) block execution. `WARNING`s (missing annotations, bare except, `while True` without an exit, mutable defaults, top-level side effects) are passed to the coder as feedback but never fail the run.
- **Arity checking** parses the planner's signature string as a function stub (`parse_signature`) and compares positional parameters. A signature mismatch would otherwise show up as a confusing `TypeError` inside a test.
- **ruff is optional.** `find_ruff()` returns `None` if it is not installed, and the report records `lint_backend="ast-only"`. Only ruff's correctness codes (`E9`, `F821`-class) are promoted to errors. Unused-import style findings stay warnings.

## The Subprocess Sandbox

The network guard is installed as a `sitecustomize` module on the child's `PYTHONPATH`, so Python imports it automatically before any test code runs:

```python
SOCKET_GUARD = '''\
"""Installed by the m07 critic sandbox: all outbound networking is disabled."""
import socket as _socket


def _deny(*_args, **_kwargs):
    raise OSError("network access is disabled inside the critic sandbox")


for _name in ("connect", "connect_ex", "sendto", "sendmsg"):
    setattr(_socket.socket, _name, _deny)
_socket.create_connection = _deny
_socket.getaddrinfo = _deny
_socket.gethostbyname = _deny
'''
```

Resource limits are applied in the child between `fork` and `exec`:

```python
def _limit_setter(limits: SandboxLimits) -> Callable[[], None] | None:
    try:
        import resource
    except ImportError:  # Windows: no setrlimit; rely on timeout only
        return None

    def apply() -> None:
        resource.setrlimit(resource.RLIMIT_CPU, (limits.cpu_seconds, limits.cpu_seconds + 1))
        resource.setrlimit(resource.RLIMIT_AS, (limits.memory_bytes, limits.memory_bytes))
        resource.setrlimit(resource.RLIMIT_FSIZE, (limits.max_file_bytes, limits.max_file_bytes))
        resource.setrlimit(resource.RLIMIT_NOFILE, (limits.max_open_files, limits.max_open_files))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    return apply
```

The execution path:

```python
    def run_python(self, workdir: Path, args: Sequence[str]) -> SandboxResult:
        """Execute ``python -s <args>`` in ``workdir`` and capture the result."""
        guard_dir = workdir / "_sandbox_guard"
        guard_dir.mkdir(exist_ok=True)
        (guard_dir / "sitecustomize.py").write_text(SOCKET_GUARD, encoding="utf-8")

        use_namespace = False
        if self.network is not NetworkIsolation.GUARD_ONLY:
            use_namespace = namespace_isolation_available()
            if self.network is NetworkIsolation.NAMESPACE and not use_namespace:
                raise SandboxUnavailableError("network namespace isolation requested but 'unshare -rn' is unavailable")

        argv: list[str] = [self.python_executable, "-s", *args]
        if use_namespace:
            unshare = shutil.which("unshare")
            assert unshare is not None  # guaranteed by the probe
            argv = [unshare, "-rn", *argv]

        logger.debug("sandbox exec cwd=%s argv=%s", workdir, argv)
        started = time.monotonic()
        process = subprocess.Popen(
            argv,
            cwd=workdir,
            env=self._environment(workdir, guard_dir),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            start_new_session=True,  # own process group so we can kill grandchildren
            preexec_fn=_limit_setter(self.limits),
        )
        timed_out = False
        try:
            stdout, stderr = process.communicate(timeout=self.limits.timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            stdout, stderr = process.communicate()
            logger.warning("sandbox timeout after %.1fs; process group killed", self.limits.timeout_s)
        return SandboxResult(
            returncode=None if timed_out else process.returncode,
            stdout=_tail(stdout),
            stderr=_tail(stderr),
            timed_out=timed_out,
            duration_s=round(time.monotonic() - started, 3),
            network_namespace=use_namespace,
        )
```

Design decisions, in the order they appear:

- **`python -s`** skips user site-packages, so a stray package in `~/.local` cannot shadow anything. `-I` cannot be used because it would also ignore our `PYTHONPATH` guard.
- **The environment is built from scratch, not copied and pruned.** Copying `os.environ` and deleting known secrets misses the secret you did not think of. Here, only `PATH`, our `PYTHONPATH` and a few determinism variables reach the child.
- **`unshare -rn`** creates an unprivileged user and network namespace. The probe runs once (`functools.cache`). In `AUTO` mode a missing `unshare` degrades to the socket guard; `NAMESPACE` mode fails closed.
- **`start_new_session=True` + `os.killpg`** kills grandchildren on timeout. `returncode=None` together with `timed_out=True` lets the critic say "infinite loop" rather than "crash".
- **`_tail` caps captured output at 64 KB**, so a test that prints in a tight loop cannot exhaust the agent's memory or context window.

## The Critic: Ground Truth First, Diagnosis Second

The planner's examples become an extra pytest module. Each test imports inside its own body, so a missing function fails one test instead of breaking collection of the whole file:

```python
def build_plan_example_tests(plan: CodePlan | None) -> str | None:
    """Turn planner examples into a pytest module (imports inside each test for isolation)."""
    if plan is None:
        return None
    lines = ["import json", "", "import pytest", ""]
    count = 0
    for spec in plan.functions:
        for index, example in enumerate(spec.examples):
            name = f"test_plan_{spec.name}_example_{index}"
            body = [
                f"def {name}() -> None:",
                f"    from solution import {spec.name}",
                f"    args = json.loads({example.args_json!r})",
            ]
            if example.raises is not None:
                exc_type = getattr(builtins, example.raises, None)
                if not (isinstance(exc_type, type) and issubclass(exc_type, BaseException)):
                    logger.warning("skipping example %s: %r is not a builtin exception", name, example.raises)
                    continue
                body += [f"    with pytest.raises({example.raises}):", f"        {spec.name}(*args)"]
            else:
                body += [f"    assert {spec.name}(*args) == json.loads({example.expected_json!r})"]
            lines += [*body, "", ""]
            count += 1
    return "\n".join(lines) if count else None
```

`check` is the gate. Policy violations mean the code never executes:

```python
    def check(self, code: str, plan: CodePlan | None) -> CheckReport:
        required = list(dict.fromkeys([*self.problem.entrypoints, *(f.name for f in (plan.functions if plan else []))]))
        signatures = {f.name: f.signature for f in plan.functions} if plan else {}
        syntax_ok, findings = analyze_source(
            code, required_functions=required, planned_signatures=signatures, allowed_imports=self.allowed_imports
        )
        backend = "ruff" if self.ruff_path else "ast-only"
        if syntax_ok and self.ruff_path:
            findings += run_ruff(code, ruff_path=self.ruff_path)

        blocking = [f for f in findings if f.severity is Severity.ERROR]
        if not syntax_ok or blocking:
            # Policy violations mean we refuse to execute the code at all.
            return CheckReport(
                syntax_ok=syntax_ok,
                static_findings=findings,
                lint_backend=backend,
                tests=TestRunReport(executed=False),
            )
        return CheckReport(
            syntax_ok=True, static_findings=findings, lint_backend=backend, tests=self._run_tests(code, plan)
        )
```

Test execution writes a hermetic workspace (solution, trusted acceptance tests, plan tests, and a local `pytest.ini` so the repository's config is not picked up) and reads results from **JUnit XML** rather than scraping console output:

```python
    def _run_tests(self, code: str, plan: CodePlan | None) -> TestRunReport:
        with tempfile.TemporaryDirectory(prefix="m07-critic-") as tmp:
            workdir = Path(tmp)
            (workdir / "solution.py").write_text(code, encoding="utf-8")
            (workdir / "test_acceptance.py").write_text(self.problem.acceptance_tests, encoding="utf-8")
            plan_tests = build_plan_example_tests(plan)
            if plan_tests:
                (workdir / "test_plan_examples.py").write_text(plan_tests, encoding="utf-8")
            (workdir / "pytest.ini").write_text(PYTEST_INI, encoding="utf-8")
            result = self.sandbox.run_python(
                workdir, ["-m", "pytest", "-q", "--tb=short", f"--junitxml={JUNIT_FILE}", "."]
            )
            junit = workdir / JUNIT_FILE
            if result.timed_out:
                return TestRunReport(executed=True, timed_out=True, stderr_tail=result.stderr[-2000:])
            if not junit.exists():
                logger.error("pytest produced no JUnit report (exit=%s)", result.returncode)
                return TestRunReport(
                    executed=True,
                    errors=1,
                    failures=[
                        TestFailure(
                            test_name="pytest-run",
                            origin="collection",
                            kind="HarnessError",
                            message=f"pytest exited {result.returncode} without a report",
                            traceback_tail=(result.stdout + result.stderr)[-2000:],
                        )
                    ],
                )
            try:
                report = parse_junit(junit)
            except ET.ParseError as exc:
                logger.error("unparsable JUnit XML: %s", exc)
                return TestRunReport(executed=True, errors=1, stderr_tail=str(exc))
            return report.model_copy(update={"stderr_tail": result.stderr[-2000:]})
```

Each failure mode has its own branch: a timeout, pytest dying before writing a report, and unparsable XML all become structured `TestRunReport`s, never exceptions that would take down the loop.

When the code fails, the deterministic diagnosis groups failures by exception kind, locates the deepest frame inside `solution.py`, and for logic bugs quotes the failing assertion with its concrete inputs:

```python
def deterministic_feedback(report: CheckReport) -> RevisionFeedback:
    """Rule-based diagnosis used when no critic LLM is configured or it fails."""
    instructions: list[str] = []
    if not report.syntax_ok:
        finding = report.static_findings[0]
        return RevisionFeedback(
            root_cause=f"{finding.message} (line {finding.line})",
            revision_instructions=[f"Fix the syntax error on line {finding.line}; return the complete module."],
            reflection="Always return a complete, syntactically valid module with no markdown fences.",
        )
    for finding in report.blocking_findings:
        instructions.append(f"[{finding.code}] line {finding.line}: {finding.message} - remove or rewrite this.")
    if report.tests.timed_out:
        instructions.append("Tests exceeded the time limit: look for an unbounded loop or exponential recursion.")

    by_kind: dict[str, list[TestFailure]] = defaultdict(list)
    for failure in report.tests.failures:
        by_kind[failure.kind].append(failure)
    ranked = sorted(by_kind.items(), key=lambda kv: -len(kv[1]))
    root_cause = "checks failed without a specific test failure"
    for position, (kind, items) in enumerate(ranked):
        sample = items[0]
        names = ", ".join(f.test_name for f in items[:3]) + (f" (+{len(items) - 3} more)" if len(items) > 3 else "")
        where = locate_in_solution(sample.traceback_tail)
        if position == 0:
            root_cause = f"{kind} in {len(items)} test(s)" + (f" at {where}" if where else "") + f": {sample.message}"
        advice = FAILURE_ADVICE.get(kind, "Reproduce the failing case by hand and fix the faulty branch.")
        location = f" at {where}" if where else ""
        check = failing_check(sample.traceback_tail)
        check_note = f" Failing check: `{check}`." if check and kind != "IndexError" else ""
        instructions.append(f"{kind} in {names}{location}: {sample.message}.{check_note} {advice}")

    if not instructions:
        instructions.append("Checks did not pass but produced no specific failure; re-read the requirements.")
    dominant = ranked[0][0] if ranked else "a static policy violation"
    lesson = FAILURE_ADVICE.get(dominant, "re-check the requirements before rewriting")
    reflection = f"A previous attempt failed with {dominant}; {lesson[0].lower()}{lesson[1:]}"
    return RevisionFeedback(root_cause=root_cause, revision_instructions=instructions, reflection=reflection)
```

Finally, `evaluate` decides pass/fail **from the report only** and asks the LLM (if configured) only to *explain*:

```python
    def evaluate(self, code: str, plan: CodePlan | None) -> Critique:
        report = self.check(code, plan)
        lint_blocks = self.fail_on_lint and any(f.source == "ruff" for f in report.static_findings)
        passed = report.tests.all_passed and not report.blocking_findings and not lint_blocks
        if passed:
            return Critique(passed=True, report=report)
        feedback: RevisionFeedback | None = None
        if self.llm is not None:
            try:
                feedback = self._llm_feedback(code, plan, report)
            except LLMError as exc:
                logger.warning("critic LLM failed (%s); using deterministic feedback", exc)
        if feedback is None:
            feedback = deterministic_feedback(report)
        return Critique(passed=False, report=report, feedback=feedback)
```

That ordering is the most important design decision in the module. The model never gets a vote on whether the tests passed.

## The Reflection Loop and Its Three Brakes

```python
    def _iterate(self, problem: AlgorithmProblem, plan: CodePlan) -> ReflectionResult:
        records: list[IterationRecord] = []
        reflections: list[str] = []
        critiques_by_hash: dict[str, Critique] = {}
        stagnant_submissions = 0
        stop_reason = StopReason.MAX_ITERATIONS
        error: str | None = None

        for iteration in range(1, self.max_iterations + 1):
            previous = records[-1] if records else None
            memory = reflections[-self.memory_window :] if self.memory_window else []
            try:
                draft = self.coder.write(
                    problem,
                    plan,
                    previous_code=previous.code if previous else None,
                    critique=previous.critique if previous else None,
                    reflections=memory,
                )
            except LLMError as exc:
                logger.error("coder failed on iteration %d: %s", iteration, exc)
                stop_reason, error = StopReason.LLM_FAILURE, str(exc)
                break

            digest = sha256(draft.module_code)
            if digest in critiques_by_hash:
                stagnant_submissions += 1
                cached = critiques_by_hash[digest]
                logger.warning(
                    "iteration %d resubmitted identical code (%d/%d)",
                    iteration,
                    stagnant_submissions,
                    self.stagnation_limit,
                )
                base = cached.feedback or RevisionFeedback(
                    root_cause="unchanged code", revision_instructions=["Change the implementation."], reflection=""
                )
                critique = cached.model_copy(
                    update={
                        "feedback": base.model_copy(
                            update={
                                "revision_instructions": [
                                    "You resubmitted byte-identical code; the same checks fail. Change the implementation.",
                                    *base.revision_instructions,
                                ]
                            }
                        )
                    }
                )
            else:
                critique = self.critic.evaluate(draft.module_code, plan)
                critiques_by_hash[digest] = critique

            record = IterationRecord(
                iteration=iteration,
                code=draft.module_code,
                code_sha256=digest,
                rationale=draft.rationale,
                critique=critique,
            )
            records.append(record)
            if self.on_iteration is not None:
                self.on_iteration(record)

            if critique.passed:
                stop_reason = StopReason.PASSED
                break
            if stagnant_submissions >= self.stagnation_limit:
                stop_reason = StopReason.STAGNATED
                break
            if critique.feedback is not None and critique.feedback.reflection:
                reflections.append(f"Iteration {iteration}: {critique.feedback.reflection}")

        best = self._best(records)
        return ReflectionResult(
            problem=problem.name,
            plan=plan,
            stop_reason=stop_reason,
            iterations=records,
            best_iteration=best.iteration if best else None,
            final_code=best.code if best else None,
            reflections=reflections,
            error=error,
        )
```

Walk through one iteration:

1. **Memory slice.** Only the last `memory_window` reflections go into the prompt.
2. **Coder call.** An `LLMError` stops the loop with `LLM_FAILURE`, but the attempts so far are still returned, so the caller gets the best partial result instead of an exception.
3. **Content hash.** If the coder resubmits byte-identical code, the critic is *not* run again (that would waste sandbox time for the same answer). The cached critique is reused with a prepended instruction ("You resubmitted byte-identical code..."), and the stagnation counter goes up.
4. **Hook.** `on_iteration` streams progress to the lab's console output, and in production to tracing.
5. **Exits.** `PASSED` and `STAGNATED` are checked here. `MAX_ITERATIONS` is the default when the `for` loop runs out.
6. **Memory write.** The reflection is stored with its iteration number, so the coder can see how the lessons developed.

Selecting the result:

```python
    @staticmethod
    def _best(records: list[IterationRecord]) -> IterationRecord | None:
        """Passing iteration if any, else highest score (later wins ties)."""
        if not records:
            return None
        for record in records:
            if record.critique.passed:
                return record
        return max(records, key=lambda r: (r.critique.report.score, r.iteration))
```

The first passing attempt wins. If nothing passed, the highest pass ratio wins, with later attempts winning ties. A late regression never becomes the final answer.

**Pitfalls when you extend this code**

- Do not let the coder see the acceptance test source. If you need visible tests, give it the planner's example tests and keep a held-out set for the final gate.
- Do not raise `max_iterations` to fix a stuck loop. Look at the reflections first: if they repeat, the feedback is not actionable, so fix the critic.
- Do not put `fail_on_lint=True` on before the coder prompt mentions lint rules, or you will spend iterations on style the model was never told about.
- Do not reuse a `ScriptedLLM` across tests. Its queues are consumed as it runs.
