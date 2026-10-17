"""Two-stage retrieval: fast bi-encoder recall, then cross-encoder precision.

```
question --(transform)--> search queries / HyDE docs
         --(embed)------> 1..n query vectors
         --(ANN search)-> top `first_stage_k` per vector
         --(RRF fuse)---> candidate pool (vector order)
         --(rerank vs ORIGINAL question)--> top `top_n` context
```
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence

import numpy as np

from .embeddings import Embedder, l2_normalize
from .models import QueryTransformation, RetrievalResult, RetrievedChunk, ScoredChunk
from .rerank import Reranker, rerank
from .vectorstore import VectorStore, Where

logger = logging.getLogger(__name__)


def reciprocal_rank_fusion(result_lists: Sequence[Sequence[ScoredChunk]], k: int = 60) -> list[RetrievedChunk]:
    """Fuse ranked lists with RRF (Module 3): ``score(d) = sum 1 / (k + rank_i(d))``.

    ``vector_score`` on the output keeps the best cosine seen for the chunk so
    downstream code can still reason about absolute similarity.
    """
    fused: dict[str, float] = {}
    best: dict[str, ScoredChunk] = {}
    first_seen: dict[str, int] = {}
    for list_index, results in enumerate(result_lists):
        for rank, hit in enumerate(results, start=1):
            cid = hit.chunk.id
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (k + rank)
            if cid not in best or hit.score > best[cid].score:
                best[cid] = hit
            first_seen.setdefault(cid, list_index * 10_000 + rank)
    order = sorted(fused, key=lambda cid: (-fused[cid], first_seen[cid]))
    return [
        RetrievedChunk(chunk=best[cid].chunk, vector_score=best[cid].score, vector_rank=r, rank=r)
        for r, cid in enumerate(order, start=1)
    ]


class TwoStageRetriever:
    """Bi-encoder candidate generation + cross-encoder re-ranking."""

    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        reranker: Reranker | None,
        first_stage_k: int = 20,
        top_n: int = 5,
        rrf_k: int = 60,
    ) -> None:
        if first_stage_k < 1 or top_n < 1:
            raise ValueError("first_stage_k and top_n must be >= 1")
        if top_n > first_stage_k:
            raise ValueError("top_n cannot exceed first_stage_k: the re-ranker can only reorder what stage 1 found")
        self.embedder = embedder
        self.store = store
        self.reranker = reranker
        self.first_stage_k = first_stage_k
        self.top_n = top_n
        self.rrf_k = rrf_k

    def _query_vectors(self, transformation: QueryTransformation) -> list[np.ndarray]:
        if transformation.hypothetical_documents:
            # HyDE: average the question vector with the hypothetical-answer vectors.
            # Keeping the question in the mix anchors retrieval if the fake doc drifts.
            question_vec = self.embedder.embed_query(transformation.original)
            doc_vecs = self.embedder.embed_documents(transformation.hypothetical_documents)
            stacked = np.vstack([question_vec[None, :], doc_vecs])
            return [l2_normalize(stacked.mean(axis=0))[0]]
        queries = transformation.search_queries or [transformation.original]
        return [self.embedder.embed_query(q) for q in queries]

    def retrieve(
        self,
        question: str,
        transformation: QueryTransformation | None = None,
        where: Where | None = None,
    ) -> RetrievalResult:
        started = time.perf_counter()
        transformation = transformation or QueryTransformation(
            original=question, strategy="identity", search_queries=[question]
        )
        result_lists = [self.store.query(v, self.first_stage_k, where) for v in self._query_vectors(transformation)]
        candidates = reciprocal_rank_fusion(result_lists, k=self.rrf_k)[: self.first_stage_k]
        stage1_ms = (time.perf_counter() - started) * 1000
        if self.reranker is None:
            reranked = candidates[: self.top_n]
        else:
            # Re-rank against the user's ORIGINAL question, never the HyDE text:
            # the hypothetical document may contain invented specifics.
            reranked = rerank(self.reranker, question, candidates, top_n=self.top_n)
        logger.debug(
            "retrieve q=%r strategy=%s candidates=%d stage1=%.1fms total=%.1fms",
            question,
            transformation.strategy,
            len(candidates),
            stage1_ms,
            (time.perf_counter() - started) * 1000,
        )
        return RetrievalResult(
            question=question, transformation=transformation, candidates=candidates, reranked=reranked
        )
