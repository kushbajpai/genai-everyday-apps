"""Extractor, summarizer, embedder and the Claude adapter (with a fake client)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from m06_agent_memory import (
    AnthropicMemoryLLM,
    ChatMessage,
    FactCandidate,
    FactExtraction,
    HashingEmbedder,
    HeuristicTokenCounter,
    MemoryLLMError,
    RuleBasedMemoryLLM,
)
from m06_agent_memory.models import SummaryOutput


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Hi, my name is Priya Raman and I live in Austin, Texas.", {("name", "Priya Raman"), ("location", "austin")}),
        ("I speak English and Hindi.", {("speaks", "english"), ("speaks", "hindi")}),
        ("I'm allergic to peanuts and shellfish.", {("allergic_to", "peanuts"), ("allergic_to", "shellfish")}),
        ("My budget is $2,000 per month.", {("budget", "$2,000 per month")}),
        ("I prefer Python over Java, and I hate long meetings.", {("prefers", "python over java"), ("dislikes", "long meetings")}),
        ("Actually, I moved to Denver last month.", {("location", "denver")}),
        ("I'm vegetarian.", {("diet", "vegetarian")}),
        ("My favorite editor is Neovim.", {("favorite_editor", "neovim")}),
        ("I must keep the trip under 14 days.", {("must", "keep the trip under 14 days")}),
        ("What is my name?", set()),
        ("The weather is nice today.", set()),
    ],
)
async def test_rule_based_extractor(text: str, expected: set[tuple[str, str]]) -> None:
    facts = await RuleBasedMemoryLLM().extract_facts(text, [])
    assert {(f.predicate, f.object) for f in facts} == expected


async def test_rule_based_summarizer_respects_budget_and_counts_condensed() -> None:
    llm = RuleBasedMemoryLLM()
    msgs = [ChatMessage(id=i, session_id="s", role="user", content=f"Point number {i} is important.", tokens=8)
            for i in range(40)]
    summary = await llm.summarize(None, msgs, max_tokens=60)
    assert HeuristicTokenCounter().count(summary) <= 60
    assert summary.startswith("[") and "earlier points condensed" in summary
    # Folding again keeps the condensed counter monotonic (hierarchical behaviour).
    again = await llm.summarize(summary, msgs[:5], max_tokens=60)
    first_n = int(summary.split()[0].strip("["))
    second_n = int(again.split()[0].strip("["))
    assert second_n >= first_n


def test_fact_candidate_normalizes_keys() -> None:
    c = FactCandidate(subject=" User ", predicate="Allergic To", object=" peanuts. ", cardinality="many")
    assert (c.subject, c.predicate, c.object) == ("user", "allergic_to", "peanuts")
    with pytest.raises(ValueError):
        FactCandidate(subject="!!", predicate="x", object="y", cardinality="one")


def test_hashing_embedder_is_deterministic_and_normalized() -> None:
    emb = HashingEmbedder(dim=256)
    a = emb.embed(["user prefers trains", "user allergic to peanuts", "the"])
    b = HashingEmbedder(dim=256).embed(["user prefers trains"])
    assert a.shape == (3, 256) and a.dtype == np.float32
    np.testing.assert_allclose(a[0], b[0])
    np.testing.assert_allclose(np.linalg.norm(a[:2], axis=1), 1.0, rtol=1e-5)
    assert not a[2].any()  # stopword-only text embeds to the zero vector
    sim = float(a[0] @ emb.embed(["which trains does she prefer"])[0])
    unrelated = float(a[0] @ emb.embed(["quarterly tax filing"])[0])
    assert sim > 0.4 > unrelated


def test_token_counter() -> None:
    c = HeuristicTokenCounter()
    assert c.count("") == 0
    assert c.count("abcd") == 1
    assert c.count("abcde") == 2
    with pytest.raises(ValueError):
        HeuristicTokenCounter(0)


# --------------------------------------------------------------------------- #
# Claude adapter with a scripted fake client (no network)
# --------------------------------------------------------------------------- #


class FakeMessages:
    def __init__(self, responses: list[Any]) -> None:
        self.responses = responses
        self.calls: list[dict[str, Any]] = []

    async def parse(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self.responses.pop(0)


def fake_client(*responses: Any) -> Any:
    return SimpleNamespace(messages=FakeMessages(list(responses)))


async def test_anthropic_adapter_extracts_with_structured_output() -> None:
    parsed = FactExtraction(facts=[FactCandidate(subject="user", predicate="name", object="Ana", cardinality="one")])
    client = fake_client(SimpleNamespace(stop_reason="end_turn", parsed_output=parsed))
    llm = AnthropicMemoryLLM(client=client)
    facts = await llm.extract_facts("I'm Ana", [])
    assert facts[0].object == "Ana"
    call = client.messages.calls[0]
    assert call["model"] == "claude-opus-5-5"
    assert call["output_format"] is FactExtraction
    assert call["output_config"] == {"effort": "low"}
    assert "temperature" not in call  # rejected by claude-opus-5-5


async def test_anthropic_adapter_summarize() -> None:
    client = fake_client(SimpleNamespace(stop_reason="end_turn", parsed_output=SummaryOutput(summary=" - user is Ana ")))
    llm = AnthropicMemoryLLM(client=client)
    msgs = [ChatMessage(session_id="s", role="user", content="I'm Ana", tokens=3)]
    assert await llm.summarize(None, msgs, 100) == "- user is Ana"


@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens"])
async def test_anthropic_adapter_rejects_bad_stop_reasons(stop_reason: str) -> None:
    client = fake_client(SimpleNamespace(stop_reason=stop_reason, parsed_output=None))
    with pytest.raises(MemoryLLMError):
        await AnthropicMemoryLLM(client=client).extract_facts("x", [])


async def test_anthropic_adapter_missing_parse() -> None:
    client = fake_client(SimpleNamespace(stop_reason="end_turn", parsed_output=None))
    with pytest.raises(MemoryLLMError, match="no parsed output"):
        await AnthropicMemoryLLM(client=client).extract_facts("x", [])


def test_anthropic_adapter_requires_key_without_client() -> None:
    with pytest.raises(MemoryLLMError, match="ANTHROPIC_API_KEY"):
        AnthropicMemoryLLM()
