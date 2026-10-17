"""Citation-bearing answer generation with structured outputs."""

from __future__ import annotations

import logging
from collections.abc import Sequence

from .llm import LLMClient
from .models import RetrievedChunk
from .prompts import ANSWER_SYSTEM, SourceRef, answer_prompt
from .schemas import CitedAnswer

logger = logging.getLogger(__name__)


def to_sources(context: Sequence[RetrievedChunk]) -> list[SourceRef]:
    """Present chunks to the model under their real, stable chunk ids."""
    return [SourceRef(id=r.chunk.id, section=r.chunk.section, text=r.chunk.text) for r in context]


class CitedAnswerGenerator:
    """Ask the LLM for a :class:`CitedAnswer` over the given context.

    Using real chunk ids (not 1..n positions) as citation keys means a
    citation can be resolved against the store long after the request -
    useful for audits - and a hallucinated id is detectable by set membership.
    """

    def __init__(self, llm: LLMClient, max_tokens: int = 2048) -> None:
        self.llm = llm
        self.max_tokens = max_tokens

    def generate(self, question: str, context: Sequence[RetrievedChunk]) -> CitedAnswer:
        if not context:
            return CitedAnswer(answerable=False, claims=[], insufficient_context_reason="no context retrieved")
        return self.llm.generate(
            system=ANSWER_SYSTEM,
            prompt=answer_prompt(question, to_sources(context)),
            schema=CitedAnswer,
            max_tokens=self.max_tokens,
        )
