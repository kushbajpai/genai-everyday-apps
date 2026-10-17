"""EnterpriseRAGPipeline - the benchmark solution to the module assignment.

Request flow::

    question
      -> HyDE rewrite (degrades to identity on failure)
      -> bi-encoder search (first_stage_k) -> cross-encoder rerank vs ORIGINAL question (top_n)
      -> RELEVANCE GATE: top rerank score < min_relevance  => refuse (no generation call)
      -> drop context chunks below max(min_chunk_relevance, relative_chunk_cutoff * top score)
      -> structured generation: CitedAnswer{answerable, claims[{text, chunk_ids}]}
      -> CITATION VALIDATION: strip ids not in context; verify each claim against its cited chunks
      -> drop unsupported claims; refuse if none survive
      -> CONFIDENCE = w * mean(rerank of cited chunks) + (1 - w) * support_ratio * mean(support score)
      -> refuse if confidence < min_confidence
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence

from pydantic import BaseModel, Field, model_validator

from .chunking import Chunker, MarkdownStructureChunker
from .embeddings import Embedder
from .errors import LLMError
from .generation import CitedAnswerGenerator
from .ingestion import IngestionPipeline, IngestionReport
from .judges import LexicalEntailmentJudge, SupportJudge
from .llm import LLMClient
from .models import (
    Citation,
    Document,
    QueryTransformation,
    RefusalReason,
    RetrievedChunk,
    VerifiedClaim,
)
from .pipeline import render_answer
from .query_transform import HyDETransformer, QueryTransformer
from .rerank import Reranker
from .retrieval import TwoStageRetriever
from .vectorstore import VectorStore, Where

logger = logging.getLogger(__name__)

REFUSAL_TEMPLATE = "I can't answer that reliably from the indexed policy documents ({reason})."


class EnterpriseRAGConfig(BaseModel):
    """Tunable thresholds. Calibrate ``min_relevance`` per re-ranker on a labelled set."""

    first_stage_k: int = Field(default=20, ge=1)
    top_n: int = Field(default=5, ge=1)
    min_relevance: float = Field(default=0.45, ge=0.0, le=1.0)
    min_chunk_relevance: float = Field(default=0.25, ge=0.0, le=1.0)
    relative_chunk_cutoff: float = Field(default=0.5, ge=0.0, le=1.0)
    min_confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    relevance_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    drop_unsupported_claims: bool = True
    hyde_documents: int = Field(default=1, ge=1)
    max_answer_tokens: int = Field(default=2048, ge=256)

    @model_validator(mode="after")
    def _check(self) -> EnterpriseRAGConfig:
        if self.top_n > self.first_stage_k:
            raise ValueError("top_n must be <= first_stage_k")
        if self.min_chunk_relevance > self.min_relevance:
            raise ValueError("min_chunk_relevance must be <= min_relevance")
        return self


class EnterpriseRAGResponse(BaseModel):
    """Everything a caller (UI, audit log, evaluator) needs about one answer."""

    question: str
    answer: str
    refused: bool
    refusal_reason: RefusalReason | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    claims: list[VerifiedClaim] = Field(default_factory=list, description="Claims kept in the answer.")
    dropped_claims: list[VerifiedClaim] = Field(default_factory=list, description="Claims removed as unsupported.")
    citations: list[Citation] = Field(default_factory=list)
    context: list[RetrievedChunk] = Field(default_factory=list, description="Re-ranked chunks shown to the LLM.")
    transformation: QueryTransformation
    diagnostics: dict[str, float] = Field(default_factory=dict)

    @property
    def cited_chunk_ids(self) -> set[str]:
        return {cid for claim in self.claims for cid in claim.chunk_ids}


class EnterpriseRAGPipeline:
    """HyDE + vector search + cross-encoder re-ranking + verified citations + refusal."""

    def __init__(
        self,
        *,
        embedder: Embedder,
        store: VectorStore,
        reranker: Reranker,
        llm: LLMClient,
        chunker: Chunker | None = None,
        judge: SupportJudge | None = None,
        transformer: QueryTransformer | None = None,
        config: EnterpriseRAGConfig | None = None,
    ) -> None:
        self.config = config or EnterpriseRAGConfig()
        self.store = store
        self.ingestion = IngestionPipeline(chunker or MarkdownStructureChunker(), embedder, store)
        self.retriever = TwoStageRetriever(
            embedder, store, reranker, first_stage_k=self.config.first_stage_k, top_n=self.config.top_n
        )
        self.transformer = transformer or HyDETransformer(llm, n_documents=self.config.hyde_documents)
        self.generator = CitedAnswerGenerator(llm, max_tokens=self.config.max_answer_tokens)
        self.judge = judge or LexicalEntailmentJudge()

    def ingest(self, documents: Sequence[Document]) -> IngestionReport:
        return self.ingestion.ingest(documents)

    # ---- helpers ----------------------------------------------------------------------

    def _refuse(
        self,
        question: str,
        reason: RefusalReason,
        transformation: QueryTransformation,
        context: Sequence[RetrievedChunk],
        diagnostics: dict[str, float],
        dropped: Sequence[VerifiedClaim] = (),
        detail: str = "",
    ) -> EnterpriseRAGResponse:
        logger.info("refusing q=%r reason=%s %s", question, reason.value, detail)
        message = REFUSAL_TEMPLATE.format(reason=reason.value.replace("_", " "))
        if detail:
            message = f"{message} {detail}"
        return EnterpriseRAGResponse(
            question=question,
            answer=message,
            refused=True,
            refusal_reason=reason,
            confidence=0.0,
            dropped_claims=list(dropped),
            context=list(context),
            transformation=transformation,
            diagnostics=diagnostics,
        )

    def _verify_claims(
        self, raw_claims: Sequence[tuple[str, Sequence[str]]], context: dict[str, RetrievedChunk]
    ) -> list[VerifiedClaim]:
        verified: list[VerifiedClaim] = []
        for text, chunk_ids in raw_claims:
            ids = list(dict.fromkeys(chunk_ids))
            valid = [cid for cid in ids if cid in context]
            rejected = [cid for cid in ids if cid not in context]
            if rejected:
                logger.warning("model cited ids not in context: %s", rejected)
            if not valid:
                verified.append(
                    VerifiedClaim(
                        text=text,
                        chunk_ids=[],
                        supported=False,
                        support_score=0.0,
                        rejected_chunk_ids=rejected,
                        reason="no valid citation",
                    )
                )
                continue
            evidence = "\n\n".join(context[cid].chunk.text for cid in valid)
            (judged,) = self.judge.verify([text], evidence)
            verified.append(
                VerifiedClaim(
                    text=text,
                    chunk_ids=valid,
                    supported=judged.supported,
                    support_score=judged.score,
                    rejected_chunk_ids=rejected,
                    reason=judged.reason,
                )
            )
        return verified

    def compute_confidence(self, kept: Sequence[VerifiedClaim], total_claims: int, context: dict[str, RetrievedChunk]) -> float:
        """Blend retrieval relevance of the evidence with how well claims are supported."""
        if not kept or total_claims == 0:
            return 0.0
        cited = {cid for c in kept for cid in c.chunk_ids}
        relevance = sum(context[cid].relevance for cid in cited) / len(cited)
        support_ratio = len(kept) / total_claims
        mean_support = sum(c.support_score for c in kept) / len(kept)
        w = self.config.relevance_weight
        return round(min(1.0, max(0.0, w * relevance + (1.0 - w) * support_ratio * mean_support)), 4)

    # ---- main entry point -------------------------------------------------------------

    def answer(self, question: str, where: Where | None = None) -> EnterpriseRAGResponse:
        if not question.strip():
            raise ValueError("question must not be empty")
        started = time.perf_counter()
        cfg = self.config
        transformation = self.transformer.transform(question)
        retrieval = self.retriever.retrieve(question, transformation, where)
        diagnostics: dict[str, float] = {
            "candidates": float(len(retrieval.candidates)),
            "retrieval_ms": round((time.perf_counter() - started) * 1000, 2),
        }
        if not retrieval.reranked:
            return self._refuse(question, RefusalReason.NO_CONTEXT, transformation, [], diagnostics)

        top_relevance = retrieval.reranked[0].relevance
        diagnostics["top_relevance"] = round(top_relevance, 4)
        if top_relevance < cfg.min_relevance:
            # Gate BEFORE generation: cheaper, and the model never sees irrelevant context.
            return self._refuse(question, RefusalReason.LOW_RELEVANCE, transformation, retrieval.reranked, diagnostics)

        # Absolute floor AND relative cutoff: a chunk scoring under half the best one is usually noise
        # that dilutes the prompt (and invites the model to cite it).
        floor = max(cfg.min_chunk_relevance, cfg.relative_chunk_cutoff * top_relevance)
        context_list = [r for r in retrieval.reranked if r.relevance >= floor]
        context = {r.chunk.id: r for r in context_list}
        diagnostics["context_chunks"] = float(len(context_list))

        try:
            raw = self.generator.generate(question, context_list)
        except LLMError as exc:
            logger.error("generation failed: %s", exc)
            return self._refuse(question, RefusalReason.GENERATION_ERROR, transformation, context_list, diagnostics)
        if not raw.answerable or not raw.claims:
            return self._refuse(
                question,
                RefusalReason.MODEL_DECLINED,
                transformation,
                context_list,
                diagnostics,
                detail=raw.insufficient_context_reason,
            )

        verified = self._verify_claims([(c.text, c.chunk_ids) for c in raw.claims], context)
        kept = [c for c in verified if c.supported] if cfg.drop_unsupported_claims else verified
        dropped = [c for c in verified if not c.supported] if cfg.drop_unsupported_claims else []
        diagnostics["claims_total"] = float(len(verified))
        diagnostics["claims_supported"] = float(sum(c.supported for c in verified))
        diagnostics["support_ratio"] = round(diagnostics["claims_supported"] / len(verified), 4)
        if not any(c.supported for c in kept):
            return self._refuse(
                question, RefusalReason.UNSUPPORTED_ANSWER, transformation, context_list, diagnostics, dropped
            )

        confidence = self.compute_confidence([c for c in kept if c.supported], len(verified), context)
        diagnostics["total_ms"] = round((time.perf_counter() - started) * 1000, 2)
        if confidence < cfg.min_confidence:
            refusal = self._refuse(
                question, RefusalReason.LOW_CONFIDENCE, transformation, context_list, diagnostics, dropped
            )
            return refusal.model_copy(update={"confidence": confidence})

        text, citations, markers = render_answer([(c.text, c.chunk_ids) for c in kept], context)
        kept = [c.model_copy(update={"markers": m}) for c, m in zip(kept, markers, strict=True)]
        return EnterpriseRAGResponse(
            question=question,
            answer=text,
            refused=False,
            confidence=confidence,
            claims=kept,
            dropped_claims=dropped,
            citations=citations,
            context=context_list,
            transformation=transformation,
            diagnostics=diagnostics,
        )
