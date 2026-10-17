"""Claim-support (NLI) judges used for citation verification and faithfulness.

The question every judge answers: *given this evidence, is this claim
entailed?* Two implementations:

* :class:`LexicalEntailmentJudge` - deterministic: content-term coverage plus a
  hard rule that every number in the claim must appear in the evidence.
  Fast, free, offline; blind to paraphrase, negation and table-cell alignment.
* :class:`LLMEntailmentJudge` - Claude with structured ``ClaimVerdicts``; one
  call judges all claims against the evidence.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, Field

from .errors import LLMError
from .llm import LLMClient
from .prompts import JUDGE_SYSTEM, nli_prompt
from .schemas import ClaimVerdicts
from .text_utils import content_terms, is_number

logger = logging.getLogger(__name__)


class ClaimSupport(BaseModel):
    claim: str
    supported: bool
    score: float = Field(ge=0.0, le=1.0)
    reason: str


@runtime_checkable
class SupportJudge(Protocol):
    def verify(self, claims: Sequence[str], evidence: str) -> list[ClaimSupport]: ...


class LexicalEntailmentJudge:
    """Coverage-based entailment proxy with a strict numeric rule."""

    def __init__(self, threshold: float = 0.7) -> None:
        if not 0.0 < threshold <= 1.0:
            raise ValueError("threshold must be in (0, 1]")
        self.threshold = threshold

    def judge_one(self, claim: str, evidence: str) -> ClaimSupport:
        claim_terms = set(content_terms(claim))
        if not claim_terms:
            return ClaimSupport(claim=claim, supported=False, score=0.0, reason="claim has no content terms")
        evidence_terms = set(content_terms(evidence))
        coverage = len(claim_terms & evidence_terms) / len(claim_terms)
        missing_numbers = sorted(t for t in claim_terms if is_number(t) and t not in evidence_terms)
        if missing_numbers:
            return ClaimSupport(
                claim=claim,
                supported=False,
                score=round(min(coverage, 0.3), 3),
                reason=f"numbers not in evidence: {', '.join(missing_numbers)}",
            )
        supported = coverage >= self.threshold
        missing = sorted(claim_terms - evidence_terms)[:5]
        reason = f"term coverage {coverage:.2f}" + (f"; missing: {', '.join(missing)}" if missing else "")
        return ClaimSupport(claim=claim, supported=supported, score=round(coverage, 3), reason=reason)

    def verify(self, claims: Sequence[str], evidence: str) -> list[ClaimSupport]:
        return [self.judge_one(c, evidence) for c in claims]


class LLMEntailmentJudge:
    """NLI with Claude. Missing or out-of-range verdicts count as *not supported*."""

    def __init__(self, llm: LLMClient, max_tokens: int = 2048) -> None:
        self.llm = llm
        self.max_tokens = max_tokens

    def verify(self, claims: Sequence[str], evidence: str) -> list[ClaimSupport]:
        if not claims:
            return []
        try:
            result = self.llm.generate(
                system=JUDGE_SYSTEM, prompt=nli_prompt(evidence, claims), schema=ClaimVerdicts, max_tokens=self.max_tokens
            )
        except LLMError:
            logger.exception("NLI judge failed; marking all %d claims unsupported", len(claims))
            return [ClaimSupport(claim=c, supported=False, score=0.0, reason="judge call failed") for c in claims]
        by_index = {v.index: v for v in result.verdicts if 0 <= v.index < len(claims)}
        out: list[ClaimSupport] = []
        for i, claim in enumerate(claims):
            verdict = by_index.get(i)
            if verdict is None:
                out.append(ClaimSupport(claim=claim, supported=False, score=0.0, reason="judge omitted this claim"))
                continue
            ok = verdict.verdict == "supported"
            out.append(ClaimSupport(claim=claim, supported=ok, score=1.0 if ok else 0.0, reason=verdict.reason))
        return out
