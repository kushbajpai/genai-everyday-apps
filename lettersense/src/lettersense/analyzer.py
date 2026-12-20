"""The GenAI core: one structured-output call to analyse, plain chat calls for follow-up Q&A."""

from __future__ import annotations

import datetime as dt
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Protocol, cast

import anthropic
from anthropic.types import MessageParam

from . import scam
from .documents import Document
from .models import LetterAnalysis

log = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-opus-5-5"

SYSTEM_PROMPT = """\
You help ordinary people understand official letters, bills, notices and messages \
(utility bills, tax or government notices, insurance, bank, medical, school, lease \
documents, and suspicious emails or texts).

Explain things the way a patient, knowledgeable friend would: plain words, short \
sentences, no legal or financial jargon. When a term is unavoidable, explain it.

Be accurate about what the document actually says. Never invent amounts, dates or \
reference numbers; if something is unclear or missing, say so. Resolve relative dates \
("within 30 days of this notice") to calendar dates only when the document gives the \
starting date. Flag anything that looks like phishing or a scam, and remind the reader \
to verify through an official channel - never through contact details in a suspicious \
message."""


class AnalysisError(RuntimeError):
    """The model could not produce a usable answer. The message is safe to show users."""


class _MessagesAPI(Protocol):
    async def parse(self, **kwargs: Any) -> Any: ...
    async def create(self, **kwargs: Any) -> Any: ...


class _Client(Protocol):
    @property
    def messages(self) -> _MessagesAPI: ...


@dataclass
class Settings:
    model: str = field(default_factory=lambda: os.getenv("LETTERSENSE_MODEL", DEFAULT_MODEL))
    effort: str = field(default_factory=lambda: os.getenv("LETTERSENSE_EFFORT", "medium"))
    # Server-side refusal fallback: if a safety classifier declines (e.g. a letter that
    # merely *mentions* a sensitive topic), the API retries on a suitable model.
    fallbacks: bool = field(
        default_factory=lambda: os.getenv("LETTERSENSE_FALLBACKS", "1") not in {"0", "false"}
    )


class LetterAnalyzer:
    def __init__(self, client: _Client | None = None, settings: Settings | None = None) -> None:
        self._client: _Client = client or anthropic.AsyncAnthropic()  # type: ignore[assignment]
        self.settings = settings or Settings()

    def _common(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.settings.model,
            "output_config": {"effort": self.settings.effort},
        }
        if self.settings.fallbacks:
            kwargs["extra_headers"] = {"anthropic-beta": "server-side-fallback-2026-07-01"}
            kwargs["extra_body"] = {"fallbacks": "default"}
        return kwargs

    @staticmethod
    def _system(today: dt.date) -> str:
        return f"{SYSTEM_PROMPT}\n\nToday's date is {today.isoformat()}."

    async def analyze(self, doc: Document, *, today: dt.date | None = None) -> LetterAnalysis:
        today = today or dt.date.today()
        try:
            response = await self._client.messages.parse(
                max_tokens=16000,
                system=self._system(today),
                messages=[
                    {
                        "role": "user",
                        "content": [
                            doc.to_content_block(),
                            {"type": "text", "text": "Analyse this document for me."},
                        ],
                    }
                ],
                output_format=LetterAnalysis,
                **self._common(),
            )
        except anthropic.APIStatusError as e:
            raise _friendly(e) from e
        except anthropic.APIConnectionError as e:
            raise AnalysisError("Could not reach the AI service. Check your connection.") from e

        _check_stop(response)
        analysis: LetterAnalysis | None = response.parsed_output
        if analysis is None:
            raise AnalysisError("The AI returned an unreadable answer. Please try again.")

        text = doc.text_content()
        if text:
            analysis.scam_risk = scam.merge(analysis.scam_risk, scam.heuristic_assessment(text))
        return analysis

    async def ask(
        self,
        doc: Document,
        analysis: LetterAnalysis,
        history: list[MessageParam],
        question: str,
        *,
        today: dt.date | None = None,
    ) -> str:
        """Answer a follow-up question. `history` is appended to in place (append-only)."""
        if not history:
            # The document block is marked for caching so repeated questions are cheaper.
            history.append(
                cast(
                    MessageParam,
                    {
                        "role": "user",
                        "content": [
                            doc.to_content_block(cache=True),
                            {
                                "type": "text",
                                "text": "Here is your earlier analysis of this document:\n"
                                + analysis.model_dump_json(indent=2),
                            },
                            {"type": "text", "text": question},
                        ],
                    },
                )
            )
        else:
            history.append({"role": "user", "content": question})

        try:
            response = await self._client.messages.create(
                max_tokens=4000,
                system=self._system(today or dt.date.today())
                + "\n\nAnswer follow-up questions briefly (under 150 words) unless asked for "
                "more. Ground every answer in the document.",
                messages=history,
                **self._common(),
            )
        except anthropic.APIStatusError as e:
            history.pop()
            raise _friendly(e) from e
        except anthropic.APIConnectionError as e:
            history.pop()
            raise AnalysisError("Could not reach the AI service. Check your connection.") from e

        try:
            _check_stop(response)
        except AnalysisError:
            history.pop()
            raise
        history.append({"role": "assistant", "content": response.content})
        return "".join(b.text for b in response.content if b.type == "text").strip()


def _check_stop(response: Any) -> None:
    if response.stop_reason == "refusal":
        log.warning("refusal: %s", getattr(response, "stop_details", None))
        raise AnalysisError("The AI declined to process this document.")
    if response.stop_reason == "max_tokens":
        raise AnalysisError("The answer was too long and got cut off. Try a shorter document.")


def _friendly(e: anthropic.APIStatusError) -> AnalysisError:
    log.error("Claude API error %s (request %s): %s", e.status_code, e.request_id, e.message)
    if isinstance(e, anthropic.AuthenticationError):
        return AnalysisError("The AI service rejected the API key. Check ANTHROPIC_API_KEY.")
    if isinstance(e, anthropic.RateLimitError):
        return AnalysisError("Too many requests right now. Please wait a minute and retry.")
    if isinstance(e, anthropic.BadRequestError):
        return AnalysisError("The document could not be processed (it may be corrupt or too big).")
    if e.status_code >= 500:
        return AnalysisError("The AI service is temporarily unavailable. Please retry shortly.")
    return AnalysisError("Something went wrong while analysing the document.")
