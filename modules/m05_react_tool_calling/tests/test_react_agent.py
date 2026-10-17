"""The scratch ReAct loop and the transcript protocol it must respect."""

from __future__ import annotations

import json
import re

import pytest

from m05_react_tool_calling import (
    Message,
    ModelRequest,
    ModelTurn,
    ReActAgent,
    ReActConfig,
    ScriptedBackend,
    TerminationReason,
    TextBlock,
    ToolRegistry,
    ToolResultBlock,
    TranscriptProtocolError,
    thought,
    tool_call,
    turn,
    validate_transcript,
)
from m05_react_tool_calling.backends import last_tool_results
from m05_react_tool_calling.errors import RateLimitedError, ScriptExhaustedError


def _final_from_calc(request: ModelRequest) -> ModelTurn:
    content, _ = last_tool_results(request)[0]
    return turn(f"Total: {json.loads(content)['result']:.2f}")


def test_full_react_run_with_parallel_calls(lab_registry: ToolRegistry) -> None:
    backend = ScriptedBackend(
        [
            turn(
                thought("Need the request and the policy."),
                tool_call("read_file", {"path": "notes/request.md"}, id="t1"),
                tool_call("read_file", {"path": "policy.txt"}, id="t2"),
            ),
            turn(
                tool_call("get_product", {"sku": "SKU-1001"}, id="t3"),
                tool_call("get_product", {"sku": "SKU-1002"}, id="t4"),
            ),
            turn(tool_call("calculate", {"expression": "(3*89.00 + 2*329.99) * 1.0825"}, id="t5")),
            _final_from_calc,
        ]
    )
    result = ReActAgent(backend, lab_registry).run("price the request")
    assert result.status is TerminationReason.COMPLETED
    assert result.final_answer == "Total: 1003.46"
    assert result.steps_used == 4 and len(result.tool_calls) == 5
    assert result.cycles[0].thoughts == ["Need the request and the policy."]
    # Parallel tool_use blocks are answered in ONE user message, in order.
    second_request = backend.requests[1]
    last = second_request.messages[-1]
    assert last.role == "user"
    assert [b.tool_use_id for b in last.content if isinstance(b, ToolResultBlock)] == ["t1", "t2"]
    # Thinking blocks are replayed verbatim in the assistant message.
    assert second_request.messages[1].content[0].type == "thinking"
    assert result.usage.output_tokens == 200
    validate_transcript(result.messages)  # the whole run is protocol-clean


def test_tool_errors_are_fed_back_not_raised(lab_registry: ToolRegistry) -> None:
    backend = ScriptedBackend(
        [
            turn(tool_call("read_file", {"path": "../../etc/passwd"}, id="bad")),
            turn("I cannot read files outside the sandbox."),
        ]
    )
    result = ReActAgent(backend, lab_registry).run("read passwd")
    assert result.ok
    block = backend.requests[1].messages[-1].content[0]
    assert isinstance(block, ToolResultBlock) and block.is_error
    assert "escapes the sandbox" in block.content
    assert block.tool_use_id == "bad"


def test_max_steps_terminates(lab_registry: ToolRegistry) -> None:
    looping = [turn(tool_call("calculate", {"expression": f"{i}+1"})) for i in range(5)]
    result = ReActAgent(ScriptedBackend(looping), lab_registry, ReActConfig(max_steps=3)).run("x")
    assert result.status is TerminationReason.MAX_STEPS
    assert result.steps_used == 3


@pytest.mark.parametrize(
    "final, status",
    [
        (turn("partial", stop_reason="max_tokens"), TerminationReason.MAX_TOKENS),
        (turn(stop_reason="refusal"), TerminationReason.REFUSAL),
        (turn("no tools", stop_reason="tool_use"), TerminationReason.PROTOCOL_ERROR),
    ],
)
def test_non_tool_stop_reasons(lab_registry: ToolRegistry, final: ModelTurn, status: TerminationReason) -> None:
    result = ReActAgent(ScriptedBackend([final]), lab_registry).run("x")
    assert result.status is status


def test_backend_error_becomes_result(lab_registry: ToolRegistry) -> None:
    result = ReActAgent(ScriptedBackend([RateLimitedError("429")]), lab_registry).run("x")
    assert result.status is TerminationReason.BACKEND_ERROR
    assert "RateLimitedError" in (result.detail or "")


def test_sequential_mode(lab_registry: ToolRegistry) -> None:
    backend = ScriptedBackend(
        [turn(tool_call("calculate", {"expression": "1+1"}), tool_call("calculate", {"expression": "2+2"})), turn("4")]
    )
    result = ReActAgent(backend, lab_registry, ReActConfig(parallel_tools=False)).run("x")
    assert [a.observation for a in result.tool_calls] == [
        '{"expression":"1+1","result":2}',
        '{"expression":"2+2","result":4}',
    ]


# ---------------------------------------------------------------- transcript protocol
def _assistant(*ids: str) -> Message:
    return Message(role="assistant", content=[tool_call("t", {}, id=i) for i in ids])


def _results(*ids: str, text_first: bool = False) -> Message:
    blocks = [ToolResultBlock(tool_use_id=i, content="ok") for i in ids]
    content = ([TextBlock(text="note")] + blocks) if text_first else blocks
    return Message(role="user", content=content)  # type: ignore[arg-type]


def test_transcript_valid_parallel() -> None:
    validate_transcript([Message.user_text("q"), _assistant("a", "b"), _results("a", "b")])


@pytest.mark.parametrize(
    "messages, fragment",
    [
        ([], "empty"),
        ([_assistant("a")], "start with a user"),
        ([Message.user_text("q"), _assistant("a")], "no tool_result"),
        ([Message.user_text("q"), _assistant("a", "b"), _results("a")], "missing=['b']"),
        ([Message.user_text("q"), _assistant("a"), _results("a", "z")], "unexpected=['z']"),
        ([Message.user_text("q"), _assistant("a"), _results("a", "a")], "duplicate"),
        ([Message.user_text("q"), _assistant("a"), _results("a", text_first=True)], "precede text"),
        ([Message.user_text("q"), Message.user_text("again")], "consecutive"),
        (
            [Message.user_text("q"), Message(role="assistant", content=[TextBlock(text="hi")]), _results("a")],
            "no preceding tool_use",
        ),
    ],
)
def test_transcript_violations(messages: list[Message], fragment: str) -> None:
    with pytest.raises(TranscriptProtocolError, match=re.escape(fragment)):
        validate_transcript(messages)


def test_split_tool_results_rejected_by_scripted_backend() -> None:
    """The classic bug: one user message per tool_result. The fake fails like the real API."""
    backend = ScriptedBackend([turn("unused")])
    history = [
        Message.user_text("q"),
        _assistant("a", "b"),
        _results("a"),
    ]
    with pytest.raises(TranscriptProtocolError):
        backend.complete(ModelRequest(system="s", messages=history, tools=[]))


def test_script_exhaustion_is_fatal() -> None:
    backend = ScriptedBackend([])
    with pytest.raises(ScriptExhaustedError):
        backend.complete(ModelRequest(system="s", messages=[Message.user_text("q")], tools=[]))
