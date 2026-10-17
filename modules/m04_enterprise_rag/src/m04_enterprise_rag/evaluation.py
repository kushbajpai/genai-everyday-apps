"""Ragas-style evaluation: the RAG Triad plus synthetic test-set generation.

Metrics (all in [0, 1], ``None`` when undefined):

* **faithfulness** = supported claims / total claims, where claims come from
  LLM decomposition of the answer and support is an NLI verdict against the
  retrieved contexts (Ragas' two-step method).
* **answer relevance** = mean cosine(embed(original question), embed(q_i))
  over N questions the LLM reverse-generates from the answer; forced to 0
  if the answer is noncommittal.
* **context relevance** = fraction of retrieved chunks judged necessary for
  answering the question.

*Triangulation*: reading the three together localises the fault - retrieval,
grounding, or answer targeting. See :func:`triangulate`.
"""

from __future__ import annotations

import logging
import random
from collections.abc import Sequence
from statistics import fmean

import numpy as np
from pydantic import BaseModel, Field

from .embeddings import Embedder
from .errors import LLMError
from .judges import ClaimSupport, LLMEntailmentJudge, SupportJudge
from .llm import LLMClient
from .models import Chunk
from .prompts import (
    JUDGE_SYSTEM,
    SourceRef,
    claim_extraction_prompt,
    context_relevance_prompt,
    question_generation_prompt,
    synthetic_qa_prompt,
)
from .schemas import ContextVerdicts, ExtractedClaims, GeneratedQuestions, SyntheticQA

logger = logging.getLogger(__name__)


class EvalSample(BaseModel):
    question: str
    answer: str
    contexts: list[str]
    refused: bool = False
    ground_truth: str | None = None
    expected_chunk_id: str | None = None
    retrieved_chunk_ids: list[str] = Field(default_factory=list)


class SampleScores(BaseModel):
    question: str
    faithfulness: float | None
    answer_relevance: float | None
    context_relevance: float | None
    retrieval_hit: bool | None = None
    refused: bool = False
    claims: list[ClaimSupport] = Field(default_factory=list)
    generated_questions: list[str] = Field(default_factory=list)
    diagnosis: list[str] = Field(default_factory=list)


class EvalReport(BaseModel):
    samples: list[SampleScores]
    mean_faithfulness: float | None
    mean_answer_relevance: float | None
    mean_context_relevance: float | None
    retrieval_hit_rate: float | None
    refusal_rate: float
    diagnosis_counts: dict[str, int]


class TriadThresholds(BaseModel):
    context_relevance: float = 0.5
    faithfulness: float = 0.8
    answer_relevance: float = 0.5


def triangulate(
    faithfulness: float | None,
    answer_relevance: float | None,
    context_relevance: float | None,
    thresholds: TriadThresholds | None = None,
) -> list[str]:
    """Map a triad reading to the most likely failing stage."""
    t = thresholds or TriadThresholds()
    issues: list[str] = []
    if context_relevance is not None and context_relevance < t.context_relevance:
        issues.append("retrieval: context is mostly irrelevant (check chunking, query rewriting, reranker)")
    if faithfulness is not None and faithfulness < t.faithfulness:
        if context_relevance is not None and context_relevance >= t.context_relevance:
            issues.append("generation: good context but unsupported claims (hallucination; tighten prompt/verify)")
        else:
            issues.append("grounding: unsupported claims on weak context (fix retrieval first)")
    if answer_relevance is not None and answer_relevance < t.answer_relevance:
        issues.append("answering: response does not address the question (off-target or evasive)")
    return issues or ["healthy"]


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b) / denom if denom else 0.0


class RagasEvaluator:
    """LLM-as-judge evaluator. Inject Claude for real scores, HeuristicLLM offline."""

    def __init__(
        self,
        llm: LLMClient,
        embedder: Embedder,
        judge: SupportJudge | None = None,
        n_questions: int = 3,
        thresholds: TriadThresholds | None = None,
    ) -> None:
        self.llm = llm
        self.embedder = embedder
        self.judge = judge or LLMEntailmentJudge(llm)
        self.n_questions = n_questions
        self.thresholds = thresholds or TriadThresholds()

    def faithfulness(self, question: str, answer: str, contexts: Sequence[str]) -> tuple[float | None, list[ClaimSupport]]:
        if not answer.strip() or not contexts:
            return None, []
        extracted = self.llm.generate(
            system=JUDGE_SYSTEM, prompt=claim_extraction_prompt(question, answer), schema=ExtractedClaims, max_tokens=1024
        )
        claims = [c.strip() for c in extracted.claims if c.strip()]
        if not claims:
            return None, []
        verdicts = self.judge.verify(claims, "\n\n".join(contexts))
        return round(sum(v.supported for v in verdicts) / len(verdicts), 4), verdicts

    def answer_relevance(self, question: str, answer: str) -> tuple[float | None, list[str]]:
        if not answer.strip():
            return None, []
        out = self.llm.generate(
            system=JUDGE_SYSTEM,
            prompt=question_generation_prompt(answer, self.n_questions),
            schema=GeneratedQuestions,
            max_tokens=512,
        )
        questions = [q for q in out.questions if q.strip()]
        if out.noncommittal or not questions:
            return 0.0, questions
        q_vec = self.embedder.embed_query(question)
        sims = [_cosine(q_vec, self.embedder.embed_query(g)) for g in questions]
        return round(max(0.0, fmean(sims)), 4), questions

    def context_relevance(self, question: str, contexts: Sequence[str]) -> float | None:
        if not contexts:
            return None
        sources = [SourceRef(id=f"ctx-{i}", section="", text=c) for i, c in enumerate(contexts)]
        out = self.llm.generate(
            system=JUDGE_SYSTEM,
            prompt=context_relevance_prompt(question, sources),
            schema=ContextVerdicts,
            max_tokens=1024,
        )
        by_id = {v.source_id: v.relevant for v in out.verdicts}
        return round(sum(by_id.get(s.id, False) for s in sources) / len(sources), 4)

    def evaluate(self, sample: EvalSample) -> SampleScores:
        hit = None if sample.expected_chunk_id is None else sample.expected_chunk_id in sample.retrieved_chunk_ids
        context_rel = self.context_relevance(sample.question, sample.contexts)
        if sample.refused:
            # Faithfulness/answer-relevance are undefined for a refusal; don't let it masquerade as 0 or 1.
            return SampleScores(
                question=sample.question,
                faithfulness=None,
                answer_relevance=None,
                context_relevance=context_rel,
                retrieval_hit=hit,
                refused=True,
                diagnosis=["refused"],
            )
        try:
            faith, claims = self.faithfulness(sample.question, sample.answer, sample.contexts)
            relevance, questions = self.answer_relevance(sample.question, sample.answer)
        except LLMError as exc:
            logger.error("judge failed for %r: %s", sample.question, exc)
            return SampleScores(
                question=sample.question,
                faithfulness=None,
                answer_relevance=None,
                context_relevance=context_rel,
                retrieval_hit=hit,
                diagnosis=[f"judge_error: {exc}"],
            )
        return SampleScores(
            question=sample.question,
            faithfulness=faith,
            answer_relevance=relevance,
            context_relevance=context_rel,
            retrieval_hit=hit,
            claims=claims,
            generated_questions=questions,
            diagnosis=triangulate(faith, relevance, context_rel, self.thresholds),
        )

    def evaluate_dataset(self, samples: Sequence[EvalSample]) -> EvalReport:
        scored = [self.evaluate(s) for s in samples]

        def mean(values: Sequence[float | None]) -> float | None:
            present = [v for v in values if v is not None]
            return round(fmean(present), 4) if present else None

        hits = [s.retrieval_hit for s in scored if s.retrieval_hit is not None]
        counts: dict[str, int] = {}
        for s in scored:
            for d in s.diagnosis:
                key = d.split(":", 1)[0]
                counts[key] = counts.get(key, 0) + 1
        return EvalReport(
            samples=scored,
            mean_faithfulness=mean([s.faithfulness for s in scored]),
            mean_answer_relevance=mean([s.answer_relevance for s in scored]),
            mean_context_relevance=mean([s.context_relevance for s in scored]),
            retrieval_hit_rate=round(sum(hits) / len(hits), 4) if hits else None,
            refusal_rate=round(sum(s.refused for s in scored) / len(scored), 4) if scored else 0.0,
            diagnosis_counts=dict(sorted(counts.items())),
        )


class SyntheticCase(BaseModel):
    question: str
    ground_truth: str
    source_chunk_id: str


class SyntheticTestsetGenerator:
    """Generate one grounded QA pair per sampled chunk (Ragas' 'simple' evolution)."""

    def __init__(self, llm: LLMClient, min_chunk_chars: int = 150) -> None:
        self.llm = llm
        self.min_chunk_chars = min_chunk_chars

    def generate(self, chunks: Sequence[Chunk], n: int, seed: int = 7) -> list[SyntheticCase]:
        eligible = [c for c in chunks if len(c.text) >= self.min_chunk_chars]
        rng = random.Random(seed)
        sample = rng.sample(eligible, k=min(n, len(eligible)))
        cases: list[SyntheticCase] = []
        for chunk in sorted(sample, key=lambda c: c.position):
            try:
                qa = self.llm.generate(
                    system=JUDGE_SYSTEM,
                    prompt=synthetic_qa_prompt(SourceRef(chunk.id, chunk.section, chunk.text)),
                    schema=SyntheticQA,
                    max_tokens=512,
                )
            except LLMError as exc:
                logger.warning("skipping chunk %s: %s", chunk.id, exc)
                continue
            if qa.question.strip() and qa.ground_truth.strip():
                cases.append(SyntheticCase(question=qa.question, ground_truth=qa.ground_truth, source_chunk_id=chunk.id))
        return cases
