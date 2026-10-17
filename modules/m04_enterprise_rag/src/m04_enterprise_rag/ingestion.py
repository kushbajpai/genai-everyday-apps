"""Ingestion: load -> chunk -> embed (batched) -> upsert, idempotently."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, Field

from .chunking import Chunker
from .embeddings import Embedder
from .errors import ChunkingError, EmbeddingError
from .models import Chunk, Document
from .vectorstore import VectorStore

logger = logging.getLogger(__name__)


class IngestionReport(BaseModel):
    """What one ingestion run did; log it, alert on ``failed_documents``."""

    documents: int = 0
    chunks_written: int = 0
    chunks_skipped_duplicate: int = 0
    failed_documents: dict[str, str] = Field(default_factory=dict)
    chunks_by_kind: dict[str, int] = Field(default_factory=dict)
    elapsed_ms: float = 0.0


def load_markdown(path: str | Path, doc_id: str | None = None) -> Document:
    """Load a Markdown file; the first ``# `` heading becomes the title."""
    file = Path(path)
    text = file.read_text(encoding="utf-8")
    title = next((ln[2:].strip() for ln in text.splitlines() if ln.startswith("# ")), file.stem)
    return Document(id=doc_id or file.stem.replace("#", "-"), title=title, text=text, source=str(file))


class IngestionPipeline:
    """Chunks documents, embeds in batches and upserts into a vector store.

    Idempotency: within a run, chunks whose text hash was already written are
    skipped (boilerplate repeated across documents); across runs, stable
    chunk ids make the store's upsert overwrite instead of duplicating.
    """

    def __init__(self, chunker: Chunker, embedder: Embedder, store: VectorStore, batch_size: int = 64) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.chunker = chunker
        self.embedder = embedder
        self.store = store
        self.batch_size = batch_size

    def ingest(self, documents: Sequence[Document]) -> IngestionReport:
        started = time.perf_counter()
        report = IngestionReport()
        seen_hashes: set[str] = set()
        pending: list[Chunk] = []
        for document in documents:
            try:
                chunks = self.chunker.split(document)
            except ChunkingError as exc:
                logger.error("chunking failed for %s: %s", document.id, exc)
                report.failed_documents[document.id] = str(exc)
                continue
            report.documents += 1
            for chunk in chunks:
                if chunk.content_hash in seen_hashes:
                    report.chunks_skipped_duplicate += 1
                    continue
                seen_hashes.add(chunk.content_hash)
                pending.append(chunk)
                report.chunks_by_kind[chunk.kind] = report.chunks_by_kind.get(chunk.kind, 0) + 1
        for start in range(0, len(pending), self.batch_size):
            batch = pending[start : start + self.batch_size]
            vectors = self.embedder.embed_documents([c.text for c in batch])
            if vectors.shape != (len(batch), self.embedder.dimension):
                raise EmbeddingError(f"embedder returned shape {vectors.shape} for batch of {len(batch)}")
            self.store.upsert(batch, vectors)
            report.chunks_written += len(batch)
        report.elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        logger.info(
            "ingested %d docs -> %d chunks (%d dup skipped) in %.1f ms",
            report.documents,
            report.chunks_written,
            report.chunks_skipped_duplicate,
            report.elapsed_ms,
        )
        return report
