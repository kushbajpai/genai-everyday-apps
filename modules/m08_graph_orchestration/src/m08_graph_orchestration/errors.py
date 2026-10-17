"""Exception hierarchy for the graph engine and the workflows built on it.

Every error the engine raises derives from :class:`GraphError` so callers can
catch one base class at the API boundary, while still being able to react to
specific failure modes (a bad graph definition is a bug; a concurrent resume is
an operational race; a transient error is retryable).
"""

from __future__ import annotations


class GraphError(Exception):
    """Base class for every error raised by the graph engine."""


class GraphDefinitionError(GraphError):
    """The graph topology is invalid (raised by ``StateGraph.compile``)."""


class InvalidUpdateError(GraphError):
    """A node returned an update the state schema cannot accept."""


class RoutingError(GraphError):
    """A conditional router returned a key that is not in its path map."""


class NodeExecutionError(GraphError):
    """A node raised a non-retryable exception (or exhausted its retries).

    The engine persists a ``failed`` checkpoint *before* raising this, so the
    run can be inspected and resumed once the underlying cause is fixed.
    """

    def __init__(self, node: str, thread_id: str, cause: BaseException) -> None:
        super().__init__(f"node {node!r} failed in thread {thread_id!r}: {cause!r}")
        self.node = node
        self.thread_id = thread_id
        self.cause = cause


class GraphRecursionError(GraphError):
    """The run exceeded ``max_steps`` -- almost always an unbounded cycle."""


class CheckpointError(GraphError):
    """The checkpointer could not read or write a checkpoint."""


class ConcurrentUpdateError(CheckpointError):
    """Optimistic-concurrency check failed: another writer advanced the thread.

    Raised when two processes try to resume the same paused run at the same
    time. Exactly one of them wins; the loser gets this error and must not
    retry blindly (re-read the state first).
    """


class ThreadNotFoundError(GraphError):
    """No checkpoints exist for the requested thread / checkpoint id."""


class ThreadExistsError(GraphError):
    """``invoke`` was called with a thread id that already has history."""


class RunNotResumableError(GraphError):
    """``resume`` was called on a run that is already completed."""


class TransientError(Exception):
    """Marker base class for errors that are safe to retry (timeouts, 429s, 5xx).

    It deliberately does *not* inherit from :class:`GraphError`: it is raised
    by node implementations (LLM clients, payment gateways), not by the engine.
    """
