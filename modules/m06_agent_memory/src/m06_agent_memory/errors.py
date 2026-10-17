"""Exception hierarchy for the memory subsystem.

Callers catch ``AgentMemoryError`` to handle any memory failure, or a
subclass when they need to distinguish storage from LLM problems. The base
class is *not* named ``MemoryError`` to avoid shadowing the Python builtin.
"""

from __future__ import annotations


class AgentMemoryError(Exception):
    """Base class for every error raised by this package."""


class StoreError(AgentMemoryError):
    """A SQLite operation failed; the enclosing transaction was rolled back."""


class ConcurrentCompactionError(AgentMemoryError):
    """Another worker compacted the same session first (optimistic-lock miss)."""


class MemoryLLMError(AgentMemoryError):
    """The summarizer/extractor model failed, refused, or returned unusable output."""


class EmbeddingError(AgentMemoryError):
    """An embedder could not be loaded or produced vectors of the wrong shape."""


class InjectedFault(AgentMemoryError):
    """Raised by a fault-injection hook in tests to simulate a crash mid-transaction."""
