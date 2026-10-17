"""Query transformation: HyDE, multi-query expansion and step-back prompting.

All transformers degrade to the identity transformation on LLM failure - a
rewrite is an optimisation, never a reason to fail the user's request.
"""

from __future__ import annotations

import logging
from typing import Protocol, runtime_checkable

from .errors import LLMError
from .llm import LLMClient
from .models import QueryTransformation
from .prompts import (
    QUERY_REWRITE_SYSTEM,
    hyde_prompt,
    multi_query_prompt,
    step_back_prompt,
)
from .schemas import HypotheticalDocuments, QueryVariants, StepBackQuestion

logger = logging.getLogger(__name__)


@runtime_checkable
class QueryTransformer(Protocol):
    def transform(self, question: str) -> QueryTransformation: ...


def _identity(question: str, reason: str | None = None) -> QueryTransformation:
    return QueryTransformation(
        original=question, strategy="identity", search_queries=[question], fallback_reason=reason
    )


class IdentityTransformer:
    """No rewriting: embed the question as-is."""

    def transform(self, question: str) -> QueryTransformation:
        return _identity(question)


class HyDETransformer:
    """Hypothetical Document Embeddings (Gao et al., 2022).

    Questions and answers live in different regions of embedding space
    ("What is the cap...?" vs "The cap is $325..."). HyDE asks the LLM to write
    a fake answer passage and searches with *its* embedding (averaged with the
    question's), moving the probe into answer-space.
    """

    def __init__(self, llm: LLMClient, n_documents: int = 1, max_chars: int = 1200) -> None:
        if n_documents < 1:
            raise ValueError("n_documents must be >= 1")
        self.llm = llm
        self.n_documents = n_documents
        self.max_chars = max_chars

    def transform(self, question: str) -> QueryTransformation:
        try:
            out = self.llm.generate(
                system=QUERY_REWRITE_SYSTEM,
                prompt=hyde_prompt(question, self.n_documents),
                schema=HypotheticalDocuments,
                max_tokens=1024,
            )
        except LLMError as exc:
            logger.warning("HyDE failed, falling back to identity: %s", exc)
            return _identity(question, f"hyde_failed: {exc}")
        passages = [p.strip()[: self.max_chars] for p in out.passages if p.strip()][: self.n_documents]
        if not passages:
            return _identity(question, "hyde_returned_no_passages")
        return QueryTransformation(
            original=question, strategy="hyde", search_queries=[question], hypothetical_documents=passages
        )


class MultiQueryTransformer:
    """Generate N rephrasings; each is searched separately and fused with RRF."""

    def __init__(self, llm: LLMClient, n_variants: int = 3) -> None:
        if n_variants < 1:
            raise ValueError("n_variants must be >= 1")
        self.llm = llm
        self.n_variants = n_variants

    def transform(self, question: str) -> QueryTransformation:
        try:
            out = self.llm.generate(
                system=QUERY_REWRITE_SYSTEM,
                prompt=multi_query_prompt(question, self.n_variants),
                schema=QueryVariants,
                max_tokens=512,
            )
        except LLMError as exc:
            logger.warning("multi-query failed, falling back to identity: %s", exc)
            return _identity(question, f"multi_query_failed: {exc}")
        # The original question always participates; dedupe case-insensitively, keep order.
        seen: set[str] = set()
        queries: list[str] = []
        for q in [question, *out.queries[: self.n_variants]]:
            key = q.strip().lower()
            if key and key not in seen:
                seen.add(key)
                queries.append(q.strip())
        return QueryTransformation(original=question, strategy="multi_query", search_queries=queries)


class StepBackTransformer:
    """Search with both the specific question and a more general 'step-back' question."""

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def transform(self, question: str) -> QueryTransformation:
        try:
            out = self.llm.generate(
                system=QUERY_REWRITE_SYSTEM, prompt=step_back_prompt(question), schema=StepBackQuestion, max_tokens=256
            )
        except LLMError as exc:
            logger.warning("step-back failed, falling back to identity: %s", exc)
            return _identity(question, f"step_back_failed: {exc}")
        step_back = out.step_back_question.strip()
        queries = [question] + ([step_back] if step_back and step_back.lower() != question.lower() else [])
        return QueryTransformation(original=question, strategy="step_back", search_queries=queries)
