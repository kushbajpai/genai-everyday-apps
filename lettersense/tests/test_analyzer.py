import datetime as dt

import anthropic
import httpx
import pytest
from conftest import FakeClient

from lettersense.analyzer import AnalysisError, LetterAnalyzer, Settings
from lettersense.documents import Document
from lettersense.models import Level

PDF = Document("bill.pdf", b"%PDF-1.4 fake")
SCAM_TEXT = Document(
    "sms.txt",
    b"URGENT: your account is suspended. Pay with gift cards within 24 hours: https://bit.ly/x",
)


def analyzer(client: FakeClient, **settings: object) -> LetterAnalyzer:
    return LetterAnalyzer(client, Settings(model="claude-opus-5-5", **settings))  # type: ignore[arg-type]


async def test_analyze_sends_structured_request(fake_client: FakeClient) -> None:
    result = await analyzer(fake_client).analyze(PDF, today=dt.date(2026, 4, 1))

    assert result.document_type == "Electricity bill"
    call = fake_client.messages.calls[0]
    assert call["output_format"].__name__ == "LetterAnalysis"
    assert call["model"] == "claude-opus-5-5"
    assert "2026-04-01" in call["system"]
    block = call["messages"][0]["content"][0]
    assert block["type"] == "document"
    assert block["source"]["media_type"] == "application/pdf"


async def test_fallbacks_enabled_by_default_and_can_be_disabled(fake_client: FakeClient) -> None:
    await analyzer(fake_client).analyze(PDF)
    await analyzer(fake_client, fallbacks=False).analyze(PDF)
    on, off = fake_client.messages.calls
    assert on["extra_body"] == {"fallbacks": "default"}
    assert on["extra_headers"]["anthropic-beta"] == "server-side-fallback-2026-07-01"
    assert "extra_body" not in off


async def test_heuristics_raise_scam_risk_for_text(fake_client: FakeClient) -> None:
    result = await analyzer(fake_client).analyze(SCAM_TEXT)
    assert result.scam_risk.level is Level.HIGH
    assert "Asks for payment in gift cards" in result.scam_risk.signals


@pytest.mark.parametrize("reason", ["refusal", "max_tokens"])
async def test_bad_stop_reasons_raise(fake_client: FakeClient, reason: str) -> None:
    fake_client.messages.stop_reason = reason
    with pytest.raises(AnalysisError):
        await analyzer(fake_client).analyze(PDF)


async def test_api_errors_become_friendly(fake_client: FakeClient) -> None:
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx.Response(429, request=request, headers={"request-id": "req_1"})
    fake_client.messages.error = anthropic.RateLimitError("slow down", response=response, body=None)
    with pytest.raises(AnalysisError, match="Too many requests"):
        await analyzer(fake_client).analyze(PDF)


async def test_ask_builds_append_only_history_with_cached_document(
    fake_client: FakeClient,
) -> None:
    a = analyzer(fake_client)
    analysis = await a.analyze(PDF)
    history: list = []  # type: ignore[type-arg]

    assert await a.ask(PDF, analysis, history, "Can I pay later?") == "Yes, you can."
    await a.ask(PDF, analysis, history, "What is the late fee?")

    first, second = fake_client.messages.calls[1:]
    assert first["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    # The second request re-sends the first exchange unchanged, then the new question.
    assert second["messages"][:2] == history[:2]
    assert second["messages"][-1] == {"role": "user", "content": "What is the late fee?"}
    assert len(history) == 4


async def test_failed_question_is_not_left_in_history(fake_client: FakeClient) -> None:
    a = analyzer(fake_client)
    analysis = await a.analyze(PDF)
    history: list = []  # type: ignore[type-arg]
    fake_client.messages.stop_reason = "refusal"
    with pytest.raises(AnalysisError):
        await a.ask(PDF, analysis, history, "?")
    assert history == []
