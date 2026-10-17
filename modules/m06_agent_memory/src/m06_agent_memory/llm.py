"""LLM-backed summarization and fact extraction behind Protocols.

Two implementations:

* ``AnthropicMemoryLLM`` - Claude (``claude-opus-5-5``) with structured
  outputs via ``client.messages.parse(..., output_format=Model)``.
* ``RuleBasedMemoryLLM`` - deterministic regex extractor + extractive
  summarizer. Used by tests, labs in offline mode, and as a degraded-mode
  fallback when the API is unavailable.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from .errors import MemoryLLMError
from .models import Cardinality, ChatMessage, Fact, FactCandidate, FactExtraction, SummaryOutput

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-opus-5-5"


@runtime_checkable
class Summarizer(Protocol):
    async def summarize(
        self, previous_summary: str | None, messages: Sequence[ChatMessage], max_tokens: int
    ) -> str:
        """Fold ``messages`` into ``previous_summary``; result must fit ``max_tokens``."""
        ...


@runtime_checkable
class FactExtractor(Protocol):
    async def extract_facts(self, text: str, known: Sequence[Fact]) -> list[FactCandidate]:
        """Return durable facts about the user stated in ``text``."""
        ...


def render_transcript(messages: Sequence[ChatMessage]) -> str:
    return "\n".join(f"[{m.role}] {m.content}" for m in messages)


# --------------------------------------------------------------------------- #
# Claude implementation
# --------------------------------------------------------------------------- #

SUMMARY_SYSTEM = """You maintain the rolling memory of a long-running assistant conversation.
You receive the previous summary (possibly empty) and new transcript turns that are about to be
deleted from the context window. Produce a single updated summary that:
- preserves every durable fact about the user (identity, preferences, constraints, decisions),
- preserves open tasks, commitments and unresolved questions,
- drops greetings, filler and anything superseded by later turns,
- is written as terse bullet points, newest information last.
Stay within the requested token budget. Never invent facts."""

EXTRACT_SYSTEM = """You extract durable facts about the user from one conversational message.
Return only facts the user states about themselves (or their stable situation) that will still
matter in future sessions: name, location, occupation, preferences, dislikes, dietary or other
constraints, budget, timezone, languages. Ignore questions, hypotheticals, and small talk.
Use subject "user" for facts about the speaker. Use short snake_case predicates and reuse the
predicates from the known facts when the meaning is the same. Mark cardinality "one" when a new
value replaces the old one (name, city, budget) and "many" when values accumulate
(preferences, allergies). Return an empty list when there is nothing durable."""


class AnthropicMemoryLLM:
    """Claude-backed summarizer + extractor using structured outputs.

    Notes on the current API for ``claude-opus-5-5``:
    * sampling params (temperature/top_p/top_k) are rejected, so determinism
      comes from the schema and the prompt, not from temperature=0;
    * effort is set via ``output_config={"effort": ...}``; memory upkeep is a
      routine task so ``low`` keeps it cheap and fast;
    * ``stop_reason`` must be checked before trusting the parsed output.
    """

    def __init__(
        self,
        client: Any | None = None,
        model: str = DEFAULT_MODEL,
        effort: str = "low",
        max_output_tokens: int = 4096,
    ) -> None:
        if client is None:
            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise MemoryLLMError("ANTHROPIC_API_KEY is not set; use RuleBasedMemoryLLM offline")
            import anthropic  # lazy: offline users never import the SDK

            client = anthropic.AsyncAnthropic()
        self._client = client
        self._model = model
        self._effort = effort
        self._max_output_tokens = max_output_tokens

    async def _parse(self, system: str, user: str, schema: type[Any]) -> Any:
        import anthropic

        try:
            response = await self._client.messages.parse(
                model=self._model,
                max_tokens=self._max_output_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_format=schema,
                output_config={"effort": self._effort},
            )
        except anthropic.RateLimitError as exc:
            raise MemoryLLMError(f"rate limited (retryable): {exc}") from exc
        except anthropic.APIStatusError as exc:
            raise MemoryLLMError(f"API error {exc.status_code}: {exc}") from exc
        except anthropic.APIConnectionError as exc:
            raise MemoryLLMError(f"connection error (retryable): {exc}") from exc

        if response.stop_reason == "refusal":
            raise MemoryLLMError("model refused the memory request")
        if response.stop_reason == "max_tokens":
            raise MemoryLLMError("structured output truncated at max_tokens")
        parsed = response.parsed_output
        if parsed is None:
            raise MemoryLLMError(f"no parsed output (stop_reason={response.stop_reason})")
        return parsed

    async def summarize(
        self, previous_summary: str | None, messages: Sequence[ChatMessage], max_tokens: int
    ) -> str:
        user = (
            f"<budget_tokens>{max_tokens}</budget_tokens>\n"
            f"<previous_summary>\n{previous_summary or '(none)'}\n</previous_summary>\n"
            f"<new_turns>\n{render_transcript(messages)}\n</new_turns>"
        )
        result: SummaryOutput = await self._parse(SUMMARY_SYSTEM, user, SummaryOutput)
        return result.summary.strip()

    async def extract_facts(self, text: str, known: Sequence[Fact]) -> list[FactCandidate]:
        known_lines = "\n".join(f"- {f.subject} {f.predicate} = {f.object}" for f in known) or "(none)"
        user = f"<known_facts>\n{known_lines}\n</known_facts>\n<message>\n{text}\n</message>"
        result: FactExtraction = await self._parse(EXTRACT_SYSTEM, user, FactExtraction)
        return result.facts


# --------------------------------------------------------------------------- #
# Deterministic offline implementation
# --------------------------------------------------------------------------- #

# An object ends at sentence punctuation followed by whitespace/end (so "$2,000"
# and "v1.5" survive), at a clause conjunction, or at end of text.
_END = r"(?=\s*(?:[.;!?](?:\s|$)|,\s|\band\b|\bbut\b|\bbecause\b|\bso\b|\bwhich\b|$))"
# List-valued predicates keep "and"/commas inside the object ("hiking and old
# bookshops") and only stop when a new first-person clause starts.
_END_LIST = r"(?=\s*(?:[.;!?](?:\s|$)|,?\s*\b(?:and|but)\s+(?:i|i'm|my)\b|\bbut\b|\bbecause\b|\bso\b|\bwhich\b|$))"
_OBJ = r"(?P<obj>[^;!?]+?)"


def _rule(prefix: str, predicate: str, cardinality: Cardinality) -> tuple[re.Pattern[str], str, Cardinality]:
    end = _END_LIST if cardinality is Cardinality.MANY else _END
    return re.compile(rf"(?i)\b{prefix}\s+{_OBJ}{end}"), predicate, cardinality


# (pattern, predicate, cardinality). Order matters: negative forms first.
_RULES: list[tuple[re.Pattern[str], str, Cardinality]] = [
    (re.compile(r"(?i:\bmy name is|\bcall me|\bi'm called|\bi am called)\s+(?P<obj>[A-Z][\w'-]*(?:\s+[A-Z][\w'-]*)?)"), "name", Cardinality.ONE),
    _rule(r"i (?:live in|am based in|'m based in|moved to|relocated to)", "location", Cardinality.ONE),
    _rule(r"(?:i work as|my role is|my job is|i'm employed as)(?: an?)?", "occupation", Cardinality.ONE),
    _rule(r"my favou?rite (?P<key>[a-z]+(?: [a-z]+)?) is", "favorite_{key}", Cardinality.ONE),
    _rule(r"i (?:don't|do not|never) (?:like|want|enjoy)", "dislikes", Cardinality.MANY),
    _rule(r"i (?:hate|dislike|can't stand|cannot stand)", "dislikes", Cardinality.MANY),
    _rule(r"i (?:don't|do not|can't|cannot) eat", "avoids_food", Cardinality.MANY),
    _rule(r"i (?:prefer|really like|like|love|enjoy)", "prefers", Cardinality.MANY),
    _rule(r"i(?:'m| am) (?:also )?allergic to", "allergic_to", Cardinality.MANY),
    (re.compile(r"(?i)\bi(?:'m| am) (?:a |an )?(?P<obj>vegetarian|vegan|pescatarian|keto)\b"), "diet", Cardinality.ONE),
    _rule(r"my (?:budget|max budget|spending limit) is", "budget", Cardinality.ONE),
    _rule(r"(?:my timezone is|i'm in the|i am in the)", "timezone", Cardinality.ONE),
    _rule(r"i speak", "speaks", Cardinality.MANY),
    _rule(r"i (?:must|have to|need to)(?: always| never)?", "must", Cardinality.MANY),
]

_MAX_OBJECT_WORDS = 6
_LEADING_ARTICLES = re.compile(r"^(?:the|a|an|to|my)\s+", re.IGNORECASE)
# Discourse filler that is not part of the value ("shellfish as well", "Denver last month").
_TRAILING_FILLER = re.compile(
    r"\s+(?:as well|too|also|whenever possible|if possible|last (?:week|month|year)|recently|"
    r"these days|now|time ?zone)$",
    re.IGNORECASE,
)
_LIST_SPLIT = re.compile(r"\s*,\s*(?:and\s+|or\s+)?|\s+(?:and|or)\s+", re.IGNORECASE)


def _clean_object(raw: str) -> str | None:
    obj = _LEADING_ARTICLES.sub("", raw.strip())
    previous = None
    while previous != obj:
        previous, obj = obj, _TRAILING_FILLER.sub("", obj)
    words = obj.split()
    if not words or len(words) > _MAX_OBJECT_WORDS:
        return None
    return " ".join(words)


def _split_values(raw: str, cardinality: Cardinality) -> list[str]:
    parts = _LIST_SPLIT.split(raw) if cardinality is Cardinality.MANY else [raw]
    return [obj for part in parts if (obj := _clean_object(part))]


class RuleBasedMemoryLLM:
    """Deterministic, offline stand-in for the LLM memory operations.

    The extractor is intentionally conservative (first-person declaratives
    only). The summarizer is extractive: one bullet per user turn, oldest
    bullets dropped first once the budget is exceeded - a crude but honest
    model of what hierarchical summarization does.
    """

    def __init__(self, bullet_chars: int = 90) -> None:
        self._bullet_chars = bullet_chars
        self.summarize_calls = 0
        self.extract_calls = 0

    async def extract_facts(self, text: str, known: Sequence[Fact]) -> list[FactCandidate]:
        self.extract_calls += 1
        if text.rstrip().endswith("?"):
            return []  # questions are not statements of fact
        found: dict[tuple[str, str], FactCandidate] = {}
        for pattern, predicate_tpl, cardinality in _RULES:
            for match in pattern.finditer(text):
                groups = match.groupdict()
                predicate = predicate_tpl.format(key=groups.get("key") or "")
                for obj in _split_values(match.group("obj"), cardinality):
                    candidate = FactCandidate(
                        subject="user",
                        predicate=predicate,
                        object=obj if predicate == "name" else obj.lower(),
                        cardinality=cardinality,
                        confidence=0.8,
                    )
                    found.setdefault((candidate.predicate, candidate.object), candidate)
        return list(found.values())

    def _bullet(self, message: ChatMessage) -> str:
        first = re.split(r"(?<=[.!?])\s", message.content.strip(), maxsplit=1)[0]
        if len(first) > self._bullet_chars:
            first = first[: self._bullet_chars - 3].rstrip() + "..."
        return f"- {message.role}: {first}"

    async def summarize(
        self, previous_summary: str | None, messages: Sequence[ChatMessage], max_tokens: int
    ) -> str:
        self.summarize_calls += 1
        omitted = 0
        bullets: list[str] = []
        for line in (previous_summary or "").splitlines():
            header = re.match(r"^\[(\d+) earlier points condensed\]$", line.strip())
            if header:
                omitted += int(header.group(1))
            elif line.startswith("- "):
                bullets.append(line)
        bullets.extend(self._bullet(m) for m in messages if m.role == "user")
        max_chars = max_tokens * 4
        while bullets and len("\n".join(bullets)) + 40 > max_chars:
            bullets.pop(0)
            omitted += 1
        lines = ([f"[{omitted} earlier points condensed]"] if omitted else []) + bullets
        return "\n".join(lines) if lines else "[no durable content]"
