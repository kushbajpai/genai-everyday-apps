"""Pydantic schemas for every *structured* LLM output in the module.

These are passed to ``client.messages.parse(output_format=...)`` so Claude's
response is constrained to the schema and validated on arrival. Rules we
follow for structured-output friendliness:

* every field is required (no defaults) - "optional" is expressed as an empty
  string or empty list so the model never has to decide whether to omit a key;
* no numeric/length constraints in the schema (they are enforced in code after
  parsing, where we can produce a useful error instead of a 400);
* descriptions double as micro-instructions to the model.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class HypotheticalDocuments(BaseModel):
    """HyDE: plausible passages that *would* answer the question."""

    passages: list[str] = Field(description="Passages written in the style of the corpus, 2-5 sentences each.")


class QueryVariants(BaseModel):
    """Multi-query expansion: diverse rephrasings of the user question."""

    queries: list[str] = Field(description="Alternative phrasings; vary vocabulary, not intent.")


class StepBackQuestion(BaseModel):
    """Step-back prompting: the more general question behind the specific one."""

    step_back_question: str = Field(description="A broader question about the underlying policy or principle.")


class CitedClaim(BaseModel):
    text: str = Field(description="One atomic factual statement, answerable from the cited sources alone.")
    chunk_ids: list[str] = Field(description="Ids of the <source> elements that support this statement.")


class CitedAnswer(BaseModel):
    """A citation-bearing answer: every claim carries the chunk ids that support it."""

    answerable: bool = Field(description="False if the sources do not contain the answer.")
    claims: list[CitedClaim] = Field(description="The answer as atomic claims, in reading order. Empty if not answerable.")
    insufficient_context_reason: str = Field(description="Why the sources are insufficient; empty if answerable.")


class ExtractedClaims(BaseModel):
    """Ragas faithfulness step 1: decompose an answer into standalone claims."""

    claims: list[str] = Field(description="Self-contained statements with pronouns resolved.")


class ClaimVerdict(BaseModel):
    index: int = Field(description="Index of the claim being judged, as given in the prompt.")
    verdict: Literal["supported", "not_supported"]
    reason: str = Field(description="One sentence quoting or pointing to the evidence.")


class ClaimVerdicts(BaseModel):
    """Ragas faithfulness step 2: NLI verdict for each claim against the context."""

    verdicts: list[ClaimVerdict]


class GeneratedQuestions(BaseModel):
    """Ragas answer relevance: questions the answer would be a good reply to."""

    questions: list[str]
    noncommittal: bool = Field(description="True if the answer is evasive, vague or a refusal.")


class ContextVerdict(BaseModel):
    source_id: str
    relevant: bool = Field(description="True if the source contains information needed to answer the question.")


class ContextVerdicts(BaseModel):
    """Context relevance: per-chunk usefulness judgement."""

    verdicts: list[ContextVerdict]


class SyntheticQA(BaseModel):
    """Synthetic test-set generation: one QA pair grounded in one source chunk."""

    question: str = Field(description="A question a real employee might ask, answerable only from the source.")
    ground_truth: str = Field(description="The correct answer, stated using only facts in the source.")
