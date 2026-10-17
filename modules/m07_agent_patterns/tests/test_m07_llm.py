"""StructuredLLM implementations: scripted fake and Anthropic adapter (with a fake client)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel

from m07_agent_patterns.llm import (
    DEFAULT_MODEL,
    AnthropicStructuredLLM,
    LLMError,
    LLMOutputError,
    LLMRefusalError,
    LLMTransportError,
    LLMTruncatedError,
    ScriptedLLM,
    ScriptExhaustedError,
)


class Answer(BaseModel):
    value: int


class Other(BaseModel):
    name: str


def test_scripted_llm_serves_per_role_queues_in_order() -> None:
    llm = ScriptedLLM({"a": [Answer(value=1), Answer(value=2)], "b": [Answer(value=9)]})
    assert llm.generate(role="b", system="s", prompt="p", output_model=Answer).value == 9
    assert llm.generate(role="a", system="s", prompt="p", output_model=Answer).value == 1
    assert llm.generate(role="a", system="s", prompt="p", output_model=Answer).value == 2
    assert llm.remaining() == {"a": 0, "b": 0}
    assert [c.role for c in llm.calls] == ["b", "a", "a"]


def test_scripted_llm_exhaustion_is_not_an_llm_error() -> None:
    llm = ScriptedLLM({"a": []})
    with pytest.raises(ScriptExhaustedError):
        llm.generate(role="a", system="", prompt="", output_model=Answer)
    assert not issubclass(ScriptExhaustedError, LLMError)


def test_scripted_llm_raises_scripted_exceptions_and_checks_types() -> None:
    llm = ScriptedLLM({"a": [LLMTransportError("boom"), Other(name="x")]})
    with pytest.raises(LLMTransportError):
        llm.generate(role="a", system="", prompt="", output_model=Answer)
    with pytest.raises(TypeError, match="expected Answer"):
        llm.generate(role="a", system="", prompt="", output_model=Answer)


def test_scripted_llm_callable_responder_sees_request() -> None:
    llm = ScriptedLLM({"a": [lambda req: Answer(value=len(req.prompt))]})
    assert llm.generate(role="a", system="", prompt="hello", output_model=Answer).value == 5


def test_scripted_llm_returns_copies() -> None:
    template = Answer(value=1)
    llm = ScriptedLLM({"a": [template]})
    result = llm.generate(role="a", system="", prompt="", output_model=Answer)
    result.value = 99
    assert template.value == 1


class FakeMessages:
    def __init__(self, response: Any = None, exc: Exception | None = None) -> None:
        self.response = response
        self.exc = exc
        self.kwargs: dict[str, Any] = {}

    def parse(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        if self.exc is not None:
            raise self.exc
        return self.response


def _response(stop_reason: str, parsed: Any) -> SimpleNamespace:
    return SimpleNamespace(
        stop_reason=stop_reason,
        parsed_output=parsed,
        usage=SimpleNamespace(input_tokens=1_000_000, output_tokens=100_000),
    )


def _adapter(messages: FakeMessages, **kwargs: Any) -> AnthropicStructuredLLM:
    return AnthropicStructuredLLM(client=SimpleNamespace(messages=messages), **kwargs)


def test_anthropic_adapter_sends_opus_compatible_request() -> None:
    messages = FakeMessages(_response("end_turn", Answer(value=3)))
    llm = _adapter(messages, effort_by_role={"coder": "high"})
    assert llm.generate(role="coder", system="sys", prompt="hi", output_model=Answer).value == 3
    sent = messages.kwargs
    assert sent["model"] == DEFAULT_MODEL == "claude-opus-5-5"
    assert sent["output_format"] is Answer
    assert sent["output_config"] == {"effort": "high"}
    assert sent["thinking"] == {"type": "adaptive"}
    assert sent["messages"] == [{"role": "user", "content": "hi"}]
    for forbidden in ("temperature", "top_p", "top_k"):
        assert forbidden not in sent
    assert llm.usage.calls == {"coder": 1}
    assert llm.usage.total_cost_usd == pytest.approx(4.0 + 2.0)


@pytest.mark.parametrize(
    ("stop_reason", "parsed", "error"),
    [
        ("refusal", None, LLMRefusalError),
        ("max_tokens", None, LLMTruncatedError),
        ("end_turn", None, LLMOutputError),
    ],
)
def test_anthropic_adapter_checks_stop_reason_before_content(
    stop_reason: str, parsed: Any, error: type[Exception]
) -> None:
    llm = _adapter(FakeMessages(_response(stop_reason, parsed)))
    with pytest.raises(error):
        llm.generate(role="r", system="", prompt="", output_model=Answer)


def test_anthropic_adapter_validates_dict_payload() -> None:
    llm = _adapter(FakeMessages(_response("end_turn", {"value": 7})))
    assert llm.generate(role="r", system="", prompt="", output_model=Answer).value == 7
    bad = _adapter(FakeMessages(_response("end_turn", {"value": "nope"})))
    with pytest.raises(LLMOutputError):
        bad.generate(role="r", system="", prompt="", output_model=Answer)


def test_anthropic_adapter_wraps_transport_errors() -> None:
    import anthropic

    httpx = pytest.importorskip("httpx")

    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    llm = _adapter(FakeMessages(exc=anthropic.APIConnectionError(request=request)))
    with pytest.raises(LLMTransportError):
        llm.generate(role="r", system="", prompt="", output_model=Answer)


def test_anthropic_adapter_requires_api_key_without_client() -> None:
    with pytest.raises(LLMError, match="ANTHROPIC_API_KEY"):
        AnthropicStructuredLLM()
