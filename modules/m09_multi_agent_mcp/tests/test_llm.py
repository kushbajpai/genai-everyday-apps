from __future__ import annotations

import json
from typing import Any

import httpx2
import pytest
from pydantic import BaseModel

from m09_multi_agent_mcp.llm import (
    AnthropicStructuredLLM,
    LLMError,
    LLMRefusalError,
    LLMTruncatedError,
    ScriptedLLM,
    ScriptExhaustedError,
)


class Verdict(BaseModel):
    answer: str


def _client(captured: list[dict[str, Any]], *, stop_reason: str = "end_turn", status: int = 200):
    import anthropic

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured.append({"body": json.loads(request.content), "headers": dict(request.headers)})
        if status != 200:
            return httpx2.Response(status, json={"type": "error", "error": {"type": "invalid_request_error", "message": "bad"}})
        return httpx2.Response(
            200,
            json={
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "model": "claude-opus-5-5",
                "content": [{"type": "text", "text": json.dumps({"answer": "42"})}],
                "stop_reason": stop_reason,
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
        )

    return anthropic.Anthropic(api_key="test-key", max_retries=0, http_client=httpx2.Client(transport=httpx2.MockTransport(handler)))


def test_request_shape_follows_current_api_rules() -> None:
    captured: list[dict[str, Any]] = []
    llm = AnthropicStructuredLLM(_client(captured), effort="high")
    out = llm.generate(agent="t", system="sys", prompt="q", schema=Verdict)
    assert out == Verdict(answer="42")
    body = captured[0]["body"]
    assert body["model"] == "claude-opus-5-5"
    assert body["thinking"] == {"type": "adaptive"}
    assert body["output_config"]["effort"] == "high"
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert body["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in captured[0]["headers"]["anthropic-beta"]
    for forbidden in ("temperature", "top_p", "top_k"):
        assert forbidden not in body
    assert body["messages"][-1]["role"] == "user"  # no assistant prefill


def test_fallbacks_can_be_disabled() -> None:
    captured: list[dict[str, Any]] = []
    AnthropicStructuredLLM(_client(captured), enable_fallbacks=False).generate(agent="t", system="s", prompt="q", schema=Verdict)
    assert "fallbacks" not in captured[0]["body"]


@pytest.mark.parametrize(("stop", "error"), [("refusal", LLMRefusalError), ("max_tokens", LLMTruncatedError)])
def test_stop_reasons_are_typed_errors(stop: str, error: type[Exception]) -> None:
    llm = AnthropicStructuredLLM(_client([], stop_reason=stop))
    with pytest.raises(error):
        llm.generate(agent="t", system="s", prompt="q", schema=Verdict)


def test_http_400_becomes_llm_error() -> None:
    with pytest.raises(LLMError, match="400"):
        AnthropicStructuredLLM(_client([], status=400)).generate(agent="t", system="s", prompt="q", schema=Verdict)


def test_scripted_llm_steps() -> None:
    llm = ScriptedLLM({"a": [Verdict(answer="1"), lambda p: Verdict(answer=p.upper()), LLMError("boom")]})
    assert llm.generate(agent="a", system="", prompt="x", schema=Verdict).answer == "1"
    assert llm.generate(agent="a", system="", prompt="hi", schema=Verdict).answer == "HI"
    with pytest.raises(LLMError, match="boom"):
        llm.generate(agent="a", system="", prompt="x", schema=Verdict)
    with pytest.raises(ScriptExhaustedError):
        llm.generate(agent="a", system="", prompt="x", schema=Verdict)
    assert [c.prompt for c in llm.calls_for("a")] == ["x", "hi", "x", "x"]


def test_scripted_llm_schema_mismatch() -> None:
    class Other(BaseModel):
        n: int

    with pytest.raises(TypeError):
        ScriptedLLM({"a": [Other(n=1)]}).generate(agent="a", system="", prompt="", schema=Verdict)
