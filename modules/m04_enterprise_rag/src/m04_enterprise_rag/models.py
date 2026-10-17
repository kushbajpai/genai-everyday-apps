"""Core typed data model shared by every stage of the pipeline.

The objects here are deliberately boring Pydantic v2 models: they are the
contract between ingestion, retrieval, generation and evaluation, and they are
what gets logged, persisted and asserted on in tests.
"""

from __future__ import annotations

import hashlib
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

ChunkKind = Literal["text", "table", "footnote"]
MetadataValue = str | int | float | bool


class Document(BaseModel):
    """A source document before chunking."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(min_length=1, description="Stable document identifier, e.g. 'fin-pol-014'.")
    title: str = Field(min_length=1)
    text: str
    source: str = Field(default="", description="URI or path the document was loaded from.")
    metadata: dict[str, MetadataValue] = Field(default_factory=dict)

    @field_validator("id")
    @classmethod
    def _id_has_no_separator(cls, value: str) -> str:
        if "#" in value:
            raise ValueError("document id must not contain '#', it is the chunk-id separator")
        return value


class Chunk(BaseModel):
    """A retrievable unit of text with enough metadata to cite it."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(description="Globally unique chunk id: '<doc_id>#<strategy>-<position>'.")
    doc_id: str
    text: str = Field(description="Exactly what is embedded, re-ranked and shown to the LLM.")
    position: int = Field(ge=0, description="0-based order of the chunk inside its document.")
    strategy: str = Field(description="Name of the chunker that produced the chunk.")
    section: str = Field(default="", description="Heading breadcrumb, e.g. '3. Lodging > 3.2 Rates'.")
    kind: ChunkKind = "text"
    footnote_ids: tuple[str, ...] = Field(default=(), description="Footnotes attached to this chunk.")
    metadata: dict[str, MetadataValue] = Field(default_factory=dict)

    @property
    def content_hash(self) -> str:
        """SHA-256 of the chunk text; used for idempotent re-ingestion."""
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


class ScoredChunk(BaseModel):
    """A first-stage (vector search) hit."""

    model_config = ConfigDict(frozen=True)

    chunk: Chunk
    score: float = Field(description="Cosine similarity in [-1, 1]; higher is closer.")


class RetrievedChunk(BaseModel):
    """A chunk after both retrieval stages, carrying the provenance of its rank."""

    model_config = ConfigDict(frozen=True)

    chunk: Chunk
    vector_score: float = Field(description="Best first-stage similarity across query variants.")
    vector_rank: int = Field(ge=1, description="1-based rank after first-stage fusion.")
    rerank_score: float | None = Field(
        default=None, description="Cross-encoder relevance in [0, 1]; None if not re-ranked."
    )
    rank: int = Field(ge=1, description="Final 1-based rank.")

    @property
    def relevance(self) -> float:
        """The best available relevance signal (re-ranker beats raw cosine)."""
        return self.rerank_score if self.rerank_score is not None else max(0.0, self.vector_score)


class QueryTransformation(BaseModel):
    """What the query-rewriting stage produced for one user question."""

    original: str
    strategy: Literal["identity", "hyde", "multi_query", "step_back"]
    search_queries: list[str] = Field(
        default_factory=list, description="Texts to embed and search independently (fused with RRF)."
    )
    hypothetical_documents: list[str] = Field(
        default_factory=list, description="HyDE passages whose embeddings are averaged with the query."
    )
    fallback_reason: str | None = Field(
        default=None, description="Set when the transformation failed and we degraded to identity."
    )


class RetrievalResult(BaseModel):
    """Output of the two-stage retriever."""

    question: str
    transformation: QueryTransformation
    candidates: list[RetrievedChunk] = Field(description="First-stage results in fused vector order.")
    reranked: list[RetrievedChunk] = Field(description="Final context in re-ranked order.")


class RefusalReason(StrEnum):
    """Why the pipeline declined to answer."""

    NO_CONTEXT = "no_context"
    LOW_RELEVANCE = "low_relevance"
    MODEL_DECLINED = "model_declined"
    UNSUPPORTED_ANSWER = "unsupported_answer"
    LOW_CONFIDENCE = "low_confidence"
    GENERATION_ERROR = "generation_error"


class Citation(BaseModel):
    """A numbered reference from the answer text to an exact source chunk."""

    marker: int = Field(ge=1, description="The [n] marker used in the answer text.")
    chunk_id: str
    doc_id: str
    section: str
    snippet: str = Field(description="First ~240 characters of the chunk, for display.")
    rerank_score: float


class VerifiedClaim(BaseModel):
    """One atomic statement of the answer and the evidence that backs it."""

    text: str
    chunk_ids: list[str]
    markers: list[int] = Field(default_factory=list)
    supported: bool
    support_score: float = Field(ge=0.0, le=1.0)
    rejected_chunk_ids: list[str] = Field(
        default_factory=list, description="Citations the model produced that were not in the context."
    )
    reason: str = ""
