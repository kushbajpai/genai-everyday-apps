"""Vector stores behind a single Protocol.

* :class:`InMemoryVectorStore` - exact cosine search with NumPy. Deterministic,
  zero setup, used by the tests. Fine up to ~100k chunks.
* :class:`ChromaVectorStore` - ChromaDB (HNSW, cosine space), ephemeral or
  persistent. We always pass embeddings explicitly and set
  ``embedding_function=None`` so Chroma never silently downloads its default
  ONNX model and so the same embedder is used for documents and queries.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from .embeddings import l2_normalize
from .errors import OptionalDependencyError, VectorStoreError
from .models import Chunk, MetadataValue, ScoredChunk

logger = logging.getLogger(__name__)

Where = Mapping[str, MetadataValue]

#: Scalar fields we mirror into the store's metadata so they can be filtered on.
FILTERABLE_FIELDS: tuple[str, ...] = ("doc_id", "section", "kind", "strategy")


@runtime_checkable
class VectorStore(Protocol):
    """Minimal surface every vector store must offer."""

    def upsert(self, chunks: Sequence[Chunk], embeddings: NDArray[np.float32]) -> None: ...

    def query(self, embedding: NDArray[np.float32], k: int, where: Where | None = None) -> list[ScoredChunk]: ...

    def get(self, ids: Sequence[str]) -> list[Chunk]: ...

    def count(self) -> int: ...

    def reset(self) -> None: ...


def _validate_batch(chunks: Sequence[Chunk], embeddings: NDArray[np.float32]) -> NDArray[np.float32]:
    matrix = np.asarray(embeddings, dtype=np.float32)
    if matrix.ndim != 2:
        raise VectorStoreError(f"embeddings must be 2-D, got shape {matrix.shape}")
    if matrix.shape[0] != len(chunks):
        raise VectorStoreError(f"{len(chunks)} chunks but {matrix.shape[0]} embeddings")
    if not np.all(np.isfinite(matrix)):
        raise VectorStoreError("embeddings contain NaN or inf")
    ids = [c.id for c in chunks]
    if len(set(ids)) != len(ids):
        raise VectorStoreError("duplicate chunk ids in a single upsert batch")
    return matrix


def _chunk_metadata(chunk: Chunk) -> dict[str, MetadataValue]:
    return {
        "doc_id": chunk.doc_id,
        "section": chunk.section,
        "kind": chunk.kind,
        "strategy": chunk.strategy,
        "position": chunk.position,
        "_chunk": chunk.model_dump_json(),
    }


class InMemoryVectorStore:
    """Exact cosine-similarity search over a NumPy matrix."""

    def __init__(self, dimension: int) -> None:
        self._dimension = dimension
        self._chunks: dict[str, Chunk] = {}
        self._order: list[str] = []
        self._matrix: NDArray[np.float32] = np.zeros((0, dimension), dtype=np.float32)

    def upsert(self, chunks: Sequence[Chunk], embeddings: NDArray[np.float32]) -> None:
        if not chunks:
            return
        matrix = l2_normalize(_validate_batch(chunks, embeddings))
        if matrix.shape[1] != self._dimension:
            raise VectorStoreError(f"expected dimension {self._dimension}, got {matrix.shape[1]}")
        index = {cid: i for i, cid in enumerate(self._order)}
        new_rows: list[NDArray[np.float32]] = []
        for chunk, row in zip(chunks, matrix, strict=True):
            if chunk.id in index:
                self._matrix[index[chunk.id]] = row
            else:
                index[chunk.id] = len(self._order)
                self._order.append(chunk.id)
                new_rows.append(row)
            self._chunks[chunk.id] = chunk
        if new_rows:
            self._matrix = np.vstack([self._matrix, np.vstack(new_rows)]).astype(np.float32)

    def query(self, embedding: NDArray[np.float32], k: int, where: Where | None = None) -> list[ScoredChunk]:
        if k <= 0 or not self._order:
            return []
        query = l2_normalize(np.asarray(embedding, dtype=np.float32))[0]
        if query.shape[0] != self._dimension:
            raise VectorStoreError(f"query dimension {query.shape[0]} != store dimension {self._dimension}")
        scores = self._matrix @ query
        candidates = range(len(self._order))
        if where:
            candidates = [
                i
                for i in candidates
                if all(_chunk_metadata(self._chunks[self._order[i]]).get(f) == v for f, v in where.items())
            ]
        # Stable sort: ties broken by insertion order, so results are reproducible.
        ranked = sorted(candidates, key=lambda i: (-float(scores[i]), i))[:k]
        return [ScoredChunk(chunk=self._chunks[self._order[i]], score=float(scores[i])) for i in ranked]

    def get(self, ids: Sequence[str]) -> list[Chunk]:
        return [self._chunks[i] for i in ids if i in self._chunks]

    def count(self) -> int:
        return len(self._order)

    def reset(self) -> None:
        self._chunks.clear()
        self._order.clear()
        self._matrix = np.zeros((0, self._dimension), dtype=np.float32)


class ChromaVectorStore:
    """ChromaDB-backed store using cosine distance (``similarity = 1 - distance``)."""

    def __init__(
        self,
        collection_name: str | None = None,
        persist_directory: str | None = None,
        client: Any | None = None,
    ) -> None:
        try:
            import chromadb
            from chromadb.config import Settings
        except ImportError as exc:  # pragma: no cover - exercised only without the dep
            raise OptionalDependencyError("chromadb", "ChromaVectorStore") from exc

        settings = Settings(anonymized_telemetry=False)
        if client is not None:
            self._client = client
        elif persist_directory:
            self._client = chromadb.PersistentClient(path=persist_directory, settings=settings)
        else:
            self._client = chromadb.EphemeralClient(settings=settings)
        # Ephemeral clients share process-wide state; a unique default name avoids cross-test bleed.
        self._name = collection_name or f"m04-{uuid.uuid4().hex[:12]}"
        self._collection = self._open()
        logger.info("chroma collection %s ready (%d items)", self._name, self._collection.count())

    def _open(self) -> Any:
        try:
            return self._client.get_or_create_collection(
                name=self._name, embedding_function=None, metadata={"hnsw:space": "cosine"}
            )
        except Exception as exc:
            raise VectorStoreError(f"could not open chroma collection {self._name!r}: {exc}") from exc

    @property
    def collection_name(self) -> str:
        return self._name

    def upsert(self, chunks: Sequence[Chunk], embeddings: NDArray[np.float32], batch_size: int = 256) -> None:
        if not chunks:
            return
        matrix = l2_normalize(_validate_batch(chunks, embeddings))
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            try:
                self._collection.upsert(
                    ids=[c.id for c in batch],
                    embeddings=matrix[start : start + batch_size].tolist(),
                    documents=[c.text for c in batch],
                    metadatas=[_chunk_metadata(c) for c in batch],
                )
            except Exception as exc:
                raise VectorStoreError(f"chroma upsert failed: {exc}") from exc

    def query(self, embedding: NDArray[np.float32], k: int, where: Where | None = None) -> list[ScoredChunk]:
        total = self._collection.count()
        if k <= 0 or total == 0:
            return []
        query = l2_normalize(np.asarray(embedding, dtype=np.float32))[0]
        chroma_where: dict[str, Any] | None = None
        if where:
            clauses = [{field: {"$eq": value}} for field, value in where.items()]
            chroma_where = clauses[0] if len(clauses) == 1 else {"$and": clauses}
        try:
            result = self._collection.query(
                query_embeddings=[query.tolist()],
                n_results=min(k, total),
                where=chroma_where,
                include=["metadatas", "distances"],
            )
        except Exception as exc:
            raise VectorStoreError(f"chroma query failed: {exc}") from exc
        metadatas = (result.get("metadatas") or [[]])[0] or []
        distances = (result.get("distances") or [[]])[0] or []
        hits: list[ScoredChunk] = []
        for meta, distance in zip(metadatas, distances, strict=True):
            if meta is None or "_chunk" not in meta:
                raise VectorStoreError("chroma returned a record without the serialized chunk")
            chunk = Chunk.model_validate_json(str(meta["_chunk"]))
            hits.append(ScoredChunk(chunk=chunk, score=1.0 - float(distance)))
        # HNSW is approximate and tie order is unspecified; impose a deterministic order.
        hits.sort(key=lambda h: (-round(h.score, 6), h.chunk.id))
        return hits

    def get(self, ids: Sequence[str]) -> list[Chunk]:
        if not ids:
            return []
        try:
            result = self._collection.get(ids=list(ids), include=["metadatas"])
        except Exception as exc:
            raise VectorStoreError(f"chroma get failed: {exc}") from exc
        by_id = {
            cid: Chunk.model_validate_json(str(meta["_chunk"]))
            for cid, meta in zip(result["ids"], result["metadatas"] or [], strict=True)
            if meta is not None
        }
        return [by_id[i] for i in ids if i in by_id]

    def count(self) -> int:
        return int(self._collection.count())

    def reset(self) -> None:
        try:
            self._client.delete_collection(self._name)
        except Exception as exc:  # collection may already be gone
            logger.debug("delete_collection(%s) ignored: %s", self._name, exc)
        self._collection = self._open()
