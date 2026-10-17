"""ResilientToolAgent harness: API failures, tool failures, loops, budgets, logging."""

from __future__ import annotations

import io
import json
import logging
import random
from collections.abc import Iterator

import pytest

from m05_react_tool_calling import (
    ModelRequest,
    ModelTurn,
    RateLimitedError,
    ResilientConfig,
    ResilientToolAgent,
    ScriptedBackend,
    TerminationReason,
    TextBlock,
    ToolRegistry,
    ToolResultBlock,
    TransientBackendError,
    call_fingerprint,
    configure_logging,
    thought,
    tool_call,
    turn,
    validate_transcript,
)
from m05_react_tool_calling.backends import last_tool_results
from m05_react_tool_calling.errors import FatalBackendError
from m05_react_tool_calling.resilient_agent import FINAL_STEP_NOTICE, sanitize_traceback


@pytest.fixture
def registry(lab_registry: ToolRegistry) -> ToolRegistry:
    rates = {"USD": 1.0, "EUR": 0.92}

    @lab_registry.tool
    def convert_currency(amount: float, currency: str) -> dict[str, float]:
        """Convert USD into another currency.

        Args:
            amount: Amount in USD.
            currency: ISO 4217 code.
        """
        return {"converted": round(amount * rates[currency], 2)}

    return lab_registry


@pytest.fixture
def sleeps() -> list[float]:
    return []


def make_agent(
    backend: ScriptedBackend, registry: ToolRegistry, sleeps: list[float], **cfg: object
) -> ResilientToolAgent:
    return ResilientToolAgent(
        backend,
        registry,
        ResilientConfig(**cfg),  # type: ignore[arg-type]
        sleep=sleeps.append,
        rng=random.Random(0),
        run_id_factory=lambda: "test-run",
    )


def results_of(backend: ScriptedBackend, request_index: int) -> list[ToolResultBlock]:
    return [b for b in backend.requests[request_index].messages[-1].content if isinstance(b, ToolResultBlock)]


# ===================================================================== backend failures
def test_rate_limit_is_retried_with_retry_after(registry: ToolRegistry, sleeps: list[float]) -> None:
    backend = ScriptedBackend([RateLimitedError("429", retry_after_s=2.5), RateLimitedError("429"), turn("done")])
    result = make_agent(backend, registry, sleeps).run("x")
    assert result.status is TerminationReason.COMPLETED
    assert sleeps[0] == 2.5  # server hint honoured
    assert 1.0 <= sleeps[1] <= 2.0  # equal-jitter backoff for attempt 1: ceiling 2s -> [1, 2]
    assert result.cycles[0].backend_retries == 2
    assert result.steps_used == 1  # retries do not consume the step budget


def test_retry_after_is_capped(registry: ToolRegistry, sleeps: list[float]) -> None:
    backend = ScriptedBackend([RateLimitedError("429", retry_after_s=3600), turn("ok")])
    make_agent(backend, registry, sleeps, max_retry_after_s=60).run("x")
    assert sleeps == [60]


def test_retries_exhausted_terminates(registry: ToolRegistry, sleeps: list[float]) -> None:
    backend = ScriptedBackend([TransientBackendError("529 overloaded")] * 4)
    result = make_agent(backend, registry, sleeps, max_backend_retries=3).run("x")
    assert result.status is TerminationReason.BACKEND_ERROR
    assert len(sleeps) == 3
    assert "TransientBackendError" in (result.detail or "")


def test_fatal_backend_error_is_not_retried(registry: ToolRegistry, sleeps: list[float]) -> None:
    backend = ScriptedBackend([FatalBackendError("400 invalid_request_error"), turn("never")])
    result = make_agent(backend, registry, sleeps).run("x")
    assert result.status is TerminationReason.BACKEND_ERROR
    assert sleeps == [] and backend.remaining == 1


def test_backoff_grows_and_is_bounded(registry: ToolRegistry, sleeps: list[float]) -> None:
    backend = ScriptedBackend([TransientBackendError("503")] * 5 + [turn("ok")])
    make_agent(backend, registry, sleeps, max_backend_retries=5, backoff_base_s=1, backoff_max_s=4).run("x")
    ceilings = [1, 2, 4, 4, 4]
    assert all(c / 2 <= s <= c for s, c in zip(sleeps, ceilings, strict=True))


# ===================================================================== self-recovery
def test_recovers_from_hallucinated_tool_name(registry: ToolRegistry, sleeps: list[float]) -> None:
    backend = ScriptedBackend(
        [
            turn(tool_call("lookup_price", {"sku": "SKU-1001"}, id="h1")),
            turn(tool_call("get_product", {"sku": "SKU-1001"}, id="h2")),
            turn("89.00 USD"),
        ]
    )
    result = make_agent(backend, registry, sleeps).run("price?")
    assert result.ok and result.final_answer == "89.00 USD"
    [err] = results_of(backend, 1)
    assert err.is_error and err.tool_use_id == "h1"
    assert "Unknown tool 'lookup_price'" in err.content and "get_product" in err.content
    assert result.tool_calls[0].error_kind == "unknown_tool"


def test_recovers_from_malformed_arguments(registry: ToolRegistry, sleeps: list[float]) -> None:
    backend = ScriptedBackend(
        [
            turn(tool_call("get_product", {"product_id": "SKU-1001"})),
            turn(tool_call("calculate", {"expression": 42})),
            turn(tool_call("get_product", {"sku": "SKU-1001"})),
            turn("ok"),
        ]
    )
    result = make_agent(backend, registry, sleeps).run("x")
    assert result.ok
    first = results_of(backend, 1)[0].content
    assert "sku: Field required" in first and "product_id: Extra inputs are not permitted" in first
    assert '"required":["sku"]' in first  # schema echoed back for self-correction
    second = results_of(backend, 2)[0].content
    assert "expression: Input should be a valid string" in second
    assert [a.error_kind for a in result.tool_calls] == ["invalid_arguments", "invalid_arguments", None]


def test_runtime_traceback_passed_back_for_self_correction(registry: ToolRegistry, sleeps: list[float]) -> None:
    def corrected(request: ModelRequest) -> ModelTurn:
        content, is_error = last_tool_results(request)[0]
        assert is_error and "KeyError: 'eur'" in content
        return turn(thought("Keys are uppercase."), tool_call("convert_currency", {"amount": 10, "currency": "EUR"}))

    backend = ScriptedBackend(
        [turn(tool_call("convert_currency", {"amount": 10, "currency": "eur"})), corrected, turn("9.20 EUR")]
    )
    result = make_agent(backend, registry, sleeps).run("convert")
    assert result.ok and result.final_answer == "9.20 EUR"
    err = results_of(backend, 1)[0].content
    assert "Traceback (most recent call last)" in err
    assert "in convert_currency" in err
    assert "/home/" not in err and "/tmp/" not in err  # absolute paths sanitised
    assert result.tool_calls[1].observation == '{"converted": 9.2}'


def test_traceback_truncation_keeps_the_tail(registry: ToolRegistry, sleeps: list[float]) -> None:
    @registry.tool
    def deep(n: int) -> int:
        """Recurse then fail."""
        if n == 0:
            raise ValueError("bottom reached")
        return deep(n - 1)

    backend = ScriptedBackend([turn(tool_call("deep", {"n": 60})), turn("ok")])
    make_agent(backend, registry, sleeps, max_traceback_chars=400).run("x")
    content = results_of(backend, 1)[0].content
    assert "[earlier frames truncated]" in content
    assert "ValueError: bottom reached" in content


def test_parallel_mixed_success_and_failure_one_message(registry: ToolRegistry, sleeps: list[float]) -> None:
    backend = ScriptedBackend(
        [
            turn(
                tool_call("get_product", {"sku": "SKU-1001"}, id="p1"),
                tool_call("nope", {}, id="p2"),
                tool_call("calculate", {"expression": "1/0"}, id="p3"),
            ),
            turn("done"),
        ]
    )
    result = make_agent(backend, registry, sleeps).run("x")
    blocks = results_of(backend, 1)
    assert [(b.tool_use_id, b.is_error) for b in blocks] == [("p1", False), ("p2", True), ("p3", True)]
    assert "division by zero" in blocks[2].content
    validate_transcript(result.messages)


# ===================================================================== loop detection
def test_fingerprint_is_order_insensitive() -> None:
    assert call_fingerprint("t", {"a": 1, "b": [1, 2]}) == call_fingerprint("t", {"b": [1, 2], "a": 1})
    assert call_fingerprint("t", {"a": 1}) != call_fingerprint("t", {"a": 2})
    assert call_fingerprint("t", {"a": 1}) != call_fingerprint("u", {"a": 1})


def test_identical_calls_warn_then_abort(registry: ToolRegistry, sleeps: list[float], inventory: object) -> None:
    stuck = turn(tool_call("get_product", {"sku": "SKU-9999"}))
    backend = ScriptedBackend([stuck, stuck, stuck, turn("never reached")])
    result = make_agent(backend, registry, sleeps).run("x")
    assert result.status is TerminationReason.LOOP_DETECTED
    assert result.steps_used == 3
    assert [a.error_kind for a in result.tool_calls] == ["execution_error", "duplicate_call", "duplicate_call"]
    assert [a.loop_count for a in result.tool_calls] == [1, 2, 3]
    warning = results_of(backend, 2)[0].content
    assert "NOT executed again" in warning and "HTTP 404" in warning
    # The duplicate was not re-executed against the API.
    assert inventory.request_log.count("GET /v1/products/SKU-9999") == 1  # type: ignore[attr-defined]
    # Even the aborting turn was answered: the transcript stays valid.
    validate_transcript(result.messages)


def test_changed_arguments_reset_nothing_but_are_allowed(registry: ToolRegistry, sleeps: list[float]) -> None:
    backend = ScriptedBackend(
        [
            turn(tool_call("calculate", {"expression": "1+1"})),
            turn(tool_call("calculate", {"expression": "1 + 1"})),  # different string -> different call
            turn("2"),
        ]
    )
    result = make_agent(backend, registry, sleeps).run("x")
    assert result.ok and not any(a.is_error for a in result.tool_calls)


def test_duplicates_within_one_turn(registry: ToolRegistry, sleeps: list[float]) -> None:
    call = {"expression": "2*2"}
    backend = ScriptedBackend(
        [
            turn(
                tool_call("calculate", call, id="d1"),
                tool_call("calculate", call, id="d2"),
                tool_call("calculate", call, id="d3"),
                tool_call("calculate", {"expression": "3*3"}, id="d4"),
            )
        ]
    )
    result = make_agent(backend, registry, sleeps).run("x")
    assert result.status is TerminationReason.LOOP_DETECTED
    kinds = [a.error_kind for a in result.tool_calls]
    assert kinds == [None, "duplicate_call", "duplicate_call", "skipped"]
    assert [b.tool_use_id for b in result.messages[-1].content if isinstance(b, ToolResultBlock)] == [
        "d1",
        "d2",
        "d3",
        "d4",
    ]


def test_custom_loop_thresholds(registry: ToolRegistry, sleeps: list[float]) -> None:
    stuck = turn(tool_call("calculate", {"expression": "1"}))
    backend = ScriptedBackend([stuck] * 5 + [turn("x")])
    result = make_agent(backend, registry, sleeps, loop_warn_threshold=3, loop_abort_threshold=5).run("x")
    assert [a.error_kind for a in result.tool_calls] == [None, None, "duplicate_call", "duplicate_call", "duplicate_call"]
    assert result.status is TerminationReason.LOOP_DETECTED


# ===================================================================== budgets
def test_step_budget_of_eight_is_enforced(registry: ToolRegistry, sleeps: list[float]) -> None:
    script = [turn(tool_call("calculate", {"expression": f"{i}*2"})) for i in range(20)]
    backend = ScriptedBackend(script)
    result = make_agent(backend, registry, sleeps).run("x")
    assert ResilientConfig().max_steps == 8
    assert result.status is TerminationReason.MAX_STEPS
    assert result.steps_used == 8 and len(backend.requests) == 8
    # The request for step 8 carries the final-step notice after the tool results.
    final_user = backend.requests[7].messages[-1]
    assert isinstance(final_user.content[-1], TextBlock)
    assert final_user.content[-1].text == FINAL_STEP_NOTICE
    assert all(
        not any(isinstance(b, TextBlock) for b in r.messages[-1].content) for r in backend.requests[1:7]
    )


def test_model_can_finish_on_last_step(registry: ToolRegistry, sleeps: list[float]) -> None:
    script = [turn(tool_call("calculate", {"expression": f"{i}+0"})) for i in range(2)] + [turn("final")]
    result = make_agent(ScriptedBackend(script), registry, sleeps, max_steps=3).run("x")
    assert result.ok and result.final_answer == "final" and result.steps_used == 3


def test_consecutive_error_streak_terminates(registry: ToolRegistry, sleeps: list[float]) -> None:
    script = [turn(tool_call(f"ghost_{i}", {})) for i in range(5)]
    result = make_agent(ScriptedBackend(script), registry, sleeps, max_consecutive_error_steps=3).run("x")
    assert result.status is TerminationReason.TOO_MANY_ERRORS
    assert result.steps_used == 3


def test_error_streak_resets_on_success(registry: ToolRegistry, sleeps: list[float]) -> None:
    script = [
        turn(tool_call("ghost_a", {})),
        turn(tool_call("ghost_b", {})),
        turn(tool_call("calculate", {"expression": "1"})),
        turn(tool_call("ghost_c", {})),
        turn(tool_call("ghost_d", {})),
        turn("done"),
    ]
    result = make_agent(ScriptedBackend(script), registry, sleeps, max_consecutive_error_steps=3).run("x")
    assert result.ok


@pytest.mark.parametrize(
    "final, status",
    [
        (turn("cut", stop_reason="max_tokens"), TerminationReason.MAX_TOKENS),
        (turn(stop_reason="refusal"), TerminationReason.REFUSAL),
        (turn("x", stop_reason="tool_use"), TerminationReason.PROTOCOL_ERROR),
    ],
)
def test_terminal_stop_reasons(
    registry: ToolRegistry, sleeps: list[float], final: ModelTurn, status: TerminationReason
) -> None:
    assert make_agent(ScriptedBackend([final]), registry, sleeps).run("x").status is status


def test_pause_turn_continues(registry: ToolRegistry, sleeps: list[float]) -> None:
    backend = ScriptedBackend([turn("working", stop_reason="pause_turn"), turn("done")])
    # pause_turn leaves an assistant message last; the real API accepts that for server tools,
    # so this test disables the strict alternation check of the fake.
    backend.enforce_protocol = False
    result = make_agent(backend, registry, sleeps).run("x")
    assert result.ok and result.steps_used == 2


def test_config_validation() -> None:
    with pytest.raises(ValueError, match="loop_abort_threshold"):
        ResilientConfig(loop_warn_threshold=4, loop_abort_threshold=3)
    with pytest.raises(ValueError, match="backoff_max_s"):
        ResilientConfig(backoff_base_s=10, backoff_max_s=1)
    with pytest.raises(ValueError):
        ResilientConfig(max_steps=0)


# ===================================================================== structured logging
@pytest.fixture
def log_stream() -> Iterator[io.StringIO]:
    stream = io.StringIO()
    configure_logging(logging.INFO, stream=stream)
    yield stream
    configure_logging(logging.WARNING)


def test_every_cycle_is_logged_as_json(
    registry: ToolRegistry, sleeps: list[float], log_stream: io.StringIO
) -> None:
    backend = ScriptedBackend(
        [
            RateLimitedError("429", retry_after_s=0),
            turn(thought("check price"), tool_call("get_product", {"sku": "SKU-1001"})),
            turn(tool_call("nope", {})),
            turn("answer"),
        ]
    )
    make_agent(backend, registry, sleeps).run("x")
    records = [json.loads(line) for line in log_stream.getvalue().splitlines()]
    events = [r["event"] for r in records if r["logger"] == "m05.resilient"]
    assert events == ["agent_started", "backend_retry", "react_cycle", "react_cycle", "react_cycle", "agent_finished"]
    cycles = [r for r in records if r["event"] == "react_cycle"]
    assert all(r["run_id"] == "test-run" for r in cycles)
    assert [c["step"] for c in cycles] == [1, 2, 3]
    assert cycles[0]["thought"] == ["check price"]
    assert cycles[0]["actions"][0]["tool"] == "get_product"
    assert cycles[0]["backend_retries"] == 1
    assert cycles[1]["actions"][0]["error_kind"] == "unknown_tool"
    assert cycles[2]["final_text"] == "answer"
    assert {"ts", "level", "observations", "steps_remaining", "output_tokens"} <= cycles[0].keys()


def test_sanitize_traceback() -> None:
    tb = 'Traceback (most recent call last):\n  File "/srv/app/secret/tools.py", line 3, in f\nKeyError: 1\n'
    assert sanitize_traceback(tb) == 'Traceback (most recent call last):\n  File "tools.py", line 3, in f\nKeyError: 1'


def test_no_final_notice_when_loop_aborts_on_penultimate_step(registry: ToolRegistry, sleeps: list[float]) -> None:
    stuck = turn(tool_call("calculate", {"expression": "7*6"}))
    backend = ScriptedBackend([stuck, stuck, stuck])
    result = make_agent(backend, registry, sleeps, max_steps=4).run("x")
    assert result.status is TerminationReason.LOOP_DETECTED and result.steps_used == 3
    last_user = result.messages[-1]
    assert not any(isinstance(b, TextBlock) for b in last_user.content)
