"""Retrieval hit-rate measurement used by the chunking lab.

A probe is a question plus the strings a chunk must contain to be useful. A
probe is a *hit at k* when at least one of the top-k chunks contains *all* of
them - i.e. the answer and the context needed to interpret it.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, Field

from .chunking import Chunker
from .embeddings import Embedder
from .ingestion import IngestionPipeline
from .models import Chunk, Document
from .rerank import Reranker
from .retrieval import TwoStageRetriever
from .text_utils import normalize_ws
from .vectorstore import InMemoryVectorStore, VectorStore

logger = logging.getLogger(__name__)


class RetrievalProbe(BaseModel):
    id: str
    category: str
    question: str
    must_contain: list[str] = Field(min_length=1)


class ProbeOutcome(BaseModel):
    probe_id: str
    category: str
    hit: bool
    hit_rank: int | None = None
    top_chunk_ids: list[str]


class HitRateReport(BaseModel):
    strategy: str
    k: int
    num_chunks: int
    hit_rate: float
    by_category: dict[str, float]
    outcomes: list[ProbeOutcome]


def load_probes(path: str | Path) -> list[RetrievalProbe]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [RetrievalProbe.model_validate(p) for p in raw["probes"]]


def chunk_satisfies(chunk: Chunk, must_contain: Sequence[str]) -> bool:
    haystack = normalize_ws(chunk.text)
    return all(normalize_ws(needle) in haystack for needle in must_contain)


def measure_hit_rate(
    document: Document,
    chunker: Chunker,
    embedder: Embedder,
    probes: Sequence[RetrievalProbe],
    k: int = 3,
    reranker: Reranker | None = None,
    first_stage_k: int = 20,
    store: VectorStore | None = None,
) -> HitRateReport:
    """Ingest ``document`` with ``chunker`` into a fresh store and score every probe."""
    store = store or InMemoryVectorStore(embedder.dimension)
    store.reset()
    report = IngestionPipeline(chunker, embedder, store).ingest([document])
    retriever = TwoStageRetriever(embedder, store, reranker, first_stage_k=max(first_stage_k, k), top_n=k)
    outcomes: list[ProbeOutcome] = []
    for probe in probes:
        top = retriever.retrieve(probe.question).reranked
        hit_rank = next((r.rank for r in top if chunk_satisfies(r.chunk, probe.must_contain)), None)
        outcomes.append(
            ProbeOutcome(
                probe_id=probe.id,
                category=probe.category,
                hit=hit_rank is not None,
                hit_rank=hit_rank,
                top_chunk_ids=[r.chunk.id for r in top],
            )
        )
    categories = sorted({o.category for o in outcomes})
    by_category = {
        c: round(sum(o.hit for o in outcomes if o.category == c) / sum(o.category == c for o in outcomes), 3)
        for c in categories
    }
    hit_rate = round(sum(o.hit for o in outcomes) / len(outcomes), 3) if outcomes else 0.0
    return HitRateReport(
        strategy=chunker.name,
        k=k,
        num_chunks=report.chunks_written,
        hit_rate=hit_rate,
        by_category=by_category,
        outcomes=outcomes,
    )


def oracle_hit_rate(chunks: Sequence[Chunk], probes: Sequence[RetrievalProbe]) -> float:
    """Upper bound: fraction of probes that *any* chunk could satisfy (retrieval-independent)."""
    if not probes:
        return 0.0
    return round(sum(any(chunk_satisfies(c, p.must_contain) for c in chunks) for p in probes) / len(probes), 3)
