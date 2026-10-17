# Assignment: Build the ResilientToolAgent

You have a correct ReAct loop (`ReActAgent`). It is not yet one you would run unattended. It gives up on the first rate limit, it will call the same failing tool until the step budget runs out, and it shows the model an error message but not the information needed to fix it. Your job is to build `ResilientToolAgent`: an autonomous agent that **always terminates**, **never corrupts its transcript**, **recovers from its own mistakes** and **explains every decision in structured logs**.

## Problem Statement

Your team is putting an internal procurement assistant into production. In a week of shadow traffic you saw these incidents:

1. A provider rate-limit burst (HTTP 429) killed 3% of runs outright, and a retry wrapper someone added later multiplied the load during an outage.
2. The model called a tool named `lookup_price` that has never existed, and the dispatcher crashed with `KeyError`.
3. The model sent `{"product_id": "SKU-1001"}` to a tool whose parameter is `sku`, which raised `TypeError` inside the tool.
4. A legacy currency helper raised `KeyError: 'eur'` on lowercase codes. The agent saw only "error" and gave up, although the traceback made the fix obvious.
5. One run called `get_product(SKU-9999)` (a 404) 41 times before a timeout killed it.
6. Nobody could reconstruct *why* any of this happened, because the logs were free-text `print` statements.

Implement `ResilientToolAgent` so that each of these incidents becomes a bounded, logged and, where possible, self-corrected event.

## Functional Requirements

**FR-1 Execution budget.** A run makes at most `max_steps` model calls (**default 8**). A step is one successful model response, whatever the number of tool calls in it. When the budget is exhausted the run ends with status `max_steps`. When exactly one model call remains, the agent must tell the model so (a text block *after* the tool results) so it can answer instead of starting new work.

**FR-2 Backend resilience.** Rate limits (429) and transient failures (5xx, overloaded, network) are retried up to `max_backend_retries` times per step with exponential backoff and jitter. A server-provided `retry-after` takes precedence over computed backoff, capped at a configured maximum. Retries do **not** consume the step budget. Fatal errors (400, 401, 403, 404) are never retried. When retries are exhausted or a fatal error occurs, the run ends with status `backend_error` and a diagnostic `detail`. It must not raise.

**FR-3 Loop detection.** Identify tool calls by a fingerprint of (tool name, canonicalised arguments), where key order must not matter. On the `loop_warn_threshold`-th identical call (default 2), do **not** execute the tool; return an `is_error` result explaining that the call is a duplicate and including the previous result. On the `loop_abort_threshold`-th identical call (default 3), end the run with status `loop_detected`. Identical calls inside the *same* turn count too.

**FR-4 Automatic error recovery.** Every model-caused tool failure becomes a `tool_result` with `is_error: true` and actionable content:

| Failure | Content must include |
|---|---|
| Unknown (hallucinated) tool | The unknown name and the list of available tools |
| Malformed arguments | Every validation error (field, message, offending value) and the tool's expected JSON Schema |
| Runtime exception | Exception type and message plus the traceback (tool frames only, truncated to `max_traceback_chars` keeping the *tail*, absolute paths reduced to basenames) |
| Timeout | The tool name and limit, and a suggestion to simplify |

**FR-5 Error streak.** If `max_consecutive_error_steps` consecutive steps (default 3) contain *only* failed tool calls, end the run with status `too_many_errors`. A step with at least one success resets the streak.

**FR-6 Stop reasons.** Handle `end_turn`/`stop_sequence` (completed, with final text), `refusal`, `max_tokens`, `pause_turn` (resend and continue) and `tool_use` without tool blocks (`protocol_error`), each with its own termination status.

**FR-7 Structured logging.** Emit exactly one JSON log line with `event="react_cycle"` per model call. It must contain at least `run_id`, `step`, `steps_remaining`, `stop_reason`, the thought(s), the actions (tool, input, `is_error`, `error_kind`, `loop_count`, `duration_ms`), observation previews, `backend_retries` and token usage. Also log `agent_started`, `backend_retry`, `loop_detected` and `agent_finished` events.

**FR-8 Result object.** `run(task) -> AgentResult` returns the status, final answer (if any), detail, every `CycleRecord`, the complete message transcript and the aggregate token usage.

## Interfaces and Constraints

Your agent must satisfy this interface (it is what the test harness imports):

```python
class ResilientConfig(BaseModel):            # frozen, extra="forbid", validated
    max_steps: int = 8
    max_backend_retries: int = 4
    backoff_base_s: float = 1.0
    backoff_max_s: float = 30.0
    max_retry_after_s: float = 60.0
    loop_warn_threshold: int = 2
    loop_abort_threshold: int = 3            # must be >= loop_warn_threshold
    max_consecutive_error_steps: int = 3
    max_traceback_chars: int = 2_000
    final_step_notice: bool = True
    # ... system_prompt, log_preview_chars

class ResilientToolAgent:
    def __init__(
        self,
        backend: LLMBackend,
        registry: ToolRegistry,
        config: ResilientConfig | None = None,
        *,
        sleep: Callable[[float], None] = time.sleep,
        rng: random.Random | None = None,
        run_id_factory: Callable[[], str] = ...,
    ) -> None: ...
    def run(self, task: str) -> AgentResult: ...
```

Constraints:

* **Pure Python core.** No LangChain, LangGraph, LlamaIndex or other agent frameworks. Pydantic v2, the standard library, `httpx` and the `anthropic` SDK (inside the backend only) are allowed.
* **Strictly typed.** Full type hints on every function. Configuration and records are Pydantic models. No bare `dict` passing between components.
* **Protocol-correct transcripts.** Every `tool_use` is answered by exactly one `tool_result` in the immediately following user message. Results precede any text block. Assistant turns are appended verbatim (thinking blocks included). The scripted backend enforces this, and so does the real API.
* **Model rules for `claude-opus-5-5`:** `tool_choice` must be `auto` (forced `any`/`tool` returns 400); no `temperature`/`top_p`/`top_k`; tools use `strict: true`.
* **Deterministic tests.** `sleep`, `rng` and `run_id_factory` are injectable, and no test may actually sleep or touch the network.
* **The agent never raises** for model-caused or provider-caused failures. Every outcome is an `AgentResult`.

## Edge Cases You Must Handle

1. Parallel tool calls in one turn where some succeed and some fail: all results go in one message, in order, each with the right `is_error`.
2. Three identical calls in the *same* turn: the first executes, the second is a duplicate, the third aborts, and any calls *after* the aborting one are answered as skipped (`error_kind="skipped"`) without being executed.
3. Arguments that differ only in key order (`{"a":1,"b":2}` vs `{"b":2,"a":1}`): the same fingerprint.
4. Arguments that differ in value formatting (`"1+1"` vs `"1 + 1"`): *different* calls. Do not over-normalise.
5. A `retry-after` of 3600 seconds: capped at `max_retry_after_s`.
6. A rate limit on every attempt: exactly `max_backend_retries` sleeps, then `backend_error`.
7. A 400 on the first attempt: zero sleeps, immediate `backend_error`.
8. A tool that recurses deeply and fails: the traceback is truncated from the front so the final exception line survives.
9. The model answers on the very last allowed step: the run is `completed`, not `max_steps`.
10. A loop abort happens in the same turn that would have triggered the final-step notice: no notice is added, because the run is ending.
11. `stop_reason="tool_use"` with zero tool blocks: `protocol_error`, not an infinite loop.
12. Invalid configuration (`loop_abort_threshold < loop_warn_threshold`, `max_steps=0`): rejected at construction time with a `ValueError`.

## Deliverables and Test Expectations

1. `src/m05_react_tool_calling/resilient_agent.py` with `ResilientConfig`, `ResilientToolAgent`, `call_fingerprint` and `sanitize_traceback`.
2. A pytest suite (`tests/test_resilient_agent.py`) that uses `ScriptedBackend` to simulate:
   * rate limits with and without `retry-after`, exhausted retries, transient 5xx and fatal 4xx;
   * hallucinated tool names, malformed arguments (missing, extra and wrong-typed fields) and tool exceptions with tracebacks, each followed by a *successful* corrected call, to prove self-recovery;
   * identical-call loops across turns and within a turn;
   * budget exhaustion at exactly 8 steps, with the final-step notice present only on the last request;
   * the JSON structure of the `react_cycle` log lines.
3. All tests pass offline in under 5 seconds with `python -m pytest modules/m05_react_tool_calling/tests`.
4. A short `DESIGN.md`-style paragraph in your PR description explaining which layer owns retries and why.

## Grading Rubric

| Criterion | Pass | Good | Production-Ready |
|---|---|---|---|
| **Termination** | `max_steps` enforced; run cannot loop forever | + loop detection aborts on identical calls | + error-streak limit, final-step notice, every exit has a distinct `TerminationReason`, and a test proves each one |
| **Backend resilience** | Retries 429 with a fixed delay | Exponential backoff, fatal 4xx not retried, retries don't consume steps | + `retry-after` honoured and capped, equal jitter, injectable sleep/RNG, single retry owner (SDK `max_retries=0`), retry count recorded per cycle |
| **Error recovery** | Tool exceptions don't crash the run; `is_error` set | Unknown-tool and validation errors include actionable detail | + schema echoed on bad args, traceback trimmed to tool frames, tail-truncated, paths sanitised; tests prove the model's *next* call succeeds |
| **Loop detection** | Detects consecutive identical calls | Canonical fingerprint (key-order-insensitive); warn then abort | + duplicates are not re-executed (no repeated side effects), same-turn duplicates handled, later calls answered as `skipped`, thresholds configurable and validated |
| **Protocol correctness** | Parallel results in one message | Thinking blocks replayed verbatim | + transcript validated in tests for every scenario, including aborts; result-before-text rule respected for the budget notice |
| **Observability** | Logs each step | JSON lines with step, tool and errors | + one `react_cycle` per model call with run_id, thoughts, actions, observation previews, tokens and retries; lifecycle events; logging can never raise |
| **Typing & code quality** | Type hints on public API | Pydantic config and records, no `Any` leaks between layers | + frozen, validated config with cross-field validators, Protocol-based backend, lint-clean, no framework dependencies |
| **Tests** | Happy path plus one failure | Every failure class in the problem statement | + edge cases 1-12 covered, deterministic, offline, < 5 s, with assertions on observable behaviour (requests sent, sleeps, log lines) rather than private state |

## Stretch Goals

* **Semantic loop detection.** Detect A-B-A-B oscillation and "near-duplicate" calls (same tool, arguments differing only in whitespace) with a configurable normaliser per tool.
* **Token budget.** Add a `max_total_tokens` budget alongside `max_steps`, and compare it with the API's beta `task_budget` (which the *model* is aware of) and with `max_tokens` (which it is not).
* **Idempotency keys.** For side-effecting tools, attach an idempotency key derived from the fingerprint so a retried step can never double-charge.
* **Human-in-the-loop gate.** Mark tools as `requires_approval=True`; the agent pauses and returns a `needs_approval` status with the pending call, and can be resumed from the saved transcript.
* **Async variant.** Port the loop to `asyncio` with `AsyncAnthropic`, `asyncio.wait_for` timeouts (which *can* cancel coroutines, unlike threads) and `asyncio.TaskGroup` for parallel tool calls.
