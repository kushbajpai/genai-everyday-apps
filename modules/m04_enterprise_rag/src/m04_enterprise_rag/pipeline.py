"""Baseline end-to-end RAG pipeline: ingest -> two-stage retrieve -> cited answer.

This is the "good default" pipeline from the code lesson. The assignment's
:class:`~m04_enterprise_rag.enterprise.EnterpriseRAGPipeline` adds HyDE, a
relevance gate, claim verification and a calibrated confidence score.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

from pydantic import BaseModel

from .chunking import Chunker, MarkdownStructureChunker
from .embeddings import Embedder
from .generation import CitedAnswerGenerator
from .ingestion import IngestionPipeline, IngestionReport
from .llm import LLMClient
from .models import Citation, Document, RetrievalResult, RetrievedChunk
from .query_transform import IdentityTransformer, QueryTransformer
from .rerank import Reranker
from .retrieval import TwoStageRetriever
from .schemas import CitedAnswer
from .vectorstore import VectorStore

logger = logging.getLogger(__name__)


class RAGAnswer(BaseModel):
    question: str
    answer: str
    answerable: bool
    citations: list[Citation]
    retrieval: RetrievalResult
    raw: CitedAnswer


def snippet(text: str, limit: int = 240) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."


def render_answer(
    claims: Sequence[tuple[str, Sequence[str]]], context: dict[str, RetrievedChunk]
) -> tuple[str, list[Citation], list[list[int]]]:
    """Number citations in order of first use and append ``[n]`` markers to each claim."""
    markers: dict[str, int] = {}
    citations: list[Citation] = []
    per_claim: list[list[int]] = []
    sentences: list[str] = []
    for text, chunk_ids in claims:
        claim_markers: list[int] = []
        for cid in chunk_ids:
            if cid not in markers:
                markers[cid] = len(markers) + 1
                hit = context[cid]
                citations.append(
                    Citation(
                        marker=markers[cid],
                        chunk_id=cid,
                        doc_id=hit.chunk.doc_id,
                        section=hit.chunk.section,
                        snippet=snippet(hit.chunk.text),
                        rerank_score=round(hit.relevance, 4),
                    )
                )
            claim_markers.append(markers[cid])
        per_claim.append(claim_markers)
        tag = "".join(f"[{m}]" for m in claim_markers)
        sentences.append(f"{text.rstrip()} {tag}".strip())
    return " ".join(sentences), citations, per_claim


class RAGPipeline:
    """Composable baseline pipeline. All collaborators are injected Protocols."""

    def __init__(
        self,
        *,
        embedder: Embedder,
        store: VectorStore,
        llm: LLMClient,
        reranker: Reranker | None,
        chunker: Chunker | None = None,
        transformer: QueryTransformer | None = None,
        first_stage_k: int = 20,
        top_n: int = 5,
    ) -> None:
        self.ingestion = IngestionPipeline(chunker or MarkdownStructureChunker(), embedder, store)
        self.retriever = TwoStageRetriever(embedder, store, reranker, first_stage_k=first_stage_k, top_n=top_n)
        self.transformer = transformer or IdentityTransformer()
        self.generator = CitedAnswerGenerator(llm)

    def ingest(self, documents: Sequence[Document]) -> IngestionReport:
        return self.ingestion.ingest(documents)

    def answer(self, question: str) -> RAGAnswer:
        retrieval = self.retriever.retrieve(question, self.transformer.transform(question))
        raw = self.generator.generate(question, retrieval.reranked)
        context = {r.chunk.id: r for r in retrieval.reranked}
        # Minimum hygiene even in the baseline: drop citations to chunks we never showed the model.
        claims = [(c.text, [cid for cid in c.chunk_ids if cid in context]) for c in raw.claims]
        text, citations, _ = render_answer(claims, context)
        return RAGAnswer(
            question=question,
            answer=text if raw.answerable else raw.insufficient_context_reason,
            answerable=raw.answerable,
            citations=citations,
            retrieval=retrieval,
            raw=raw,
        )
