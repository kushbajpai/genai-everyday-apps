"""Exception hierarchy for the Module 4 RAG stack.

Every component raises a subclass of :class:`RAGError` so callers can catch the
whole family at a service boundary while still discriminating on cause.
"""

from __future__ import annotations


class RAGError(Exception):
    """Base class for all errors raised by this package."""


class ChunkingError(RAGError):
    """A document could not be split into chunks."""


class EmbeddingError(RAGError):
    """An embedder failed or returned malformed vectors."""


class VectorStoreError(RAGError):
    """The vector store rejected an operation or returned malformed data."""


class RerankError(RAGError):
    """A re-ranker failed (model load, HTTP error, malformed response)."""


class LLMError(RAGError):
    """An LLM call failed, was refused, truncated, or returned unparseable output."""


class OptionalDependencyError(RAGError):
    """An optional backend was requested but its package is not installed."""

    def __init__(self, package: str, purpose: str) -> None:
        super().__init__(
            f"The optional package '{package}' is required for {purpose}. "
            f"Install it with: pip install {package}"
        )
        self.package = package
        self.purpose = purpose
