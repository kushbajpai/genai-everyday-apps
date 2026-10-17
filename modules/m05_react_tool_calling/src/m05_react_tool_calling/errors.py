"""Exception hierarchy for the tool-calling stack.

Two families, deliberately separate:

* ``ToolError`` subclasses describe problems the *model* caused or can fix
  (unknown tool, bad arguments, a tool that raised). They are converted into
  ``tool_result`` blocks with ``is_error: true`` and fed back to the model.
* ``BackendError`` subclasses describe problems talking to the LLM provider.
  They are handled by the agent's retry policy and never shown to the model.
"""

from __future__ import annotations


class M05Error(Exception):
    """Root of every exception raised by this package."""


# --------------------------------------------------------------------------- registry
class RegistryError(M05Error):
    """A tool could not be registered (programming error, raised at import time)."""


# --------------------------------------------------------------------------- tools
class ToolError(M05Error):
    """A tool call failed in a way the model may be able to correct."""


class ToolNotFoundError(ToolError):
    def __init__(self, name: str, available: list[str]) -> None:
        self.name = name
        self.available = available
        super().__init__(f"Unknown tool {name!r}. Available tools: {', '.join(available) or '(none)'}")


class ToolArgumentError(ToolError):
    def __init__(self, name: str, details: list[str]) -> None:
        self.name = name
        self.details = details
        super().__init__(f"Invalid arguments for tool {name!r}: " + "; ".join(details))


class ToolExecutionError(ToolError):
    def __init__(self, name: str, cause: BaseException, traceback_text: str) -> None:
        self.name = name
        self.cause = cause
        self.traceback_text = traceback_text
        super().__init__(f"Tool {name!r} raised {type(cause).__name__}: {cause}")


class ToolTimeoutError(ToolError):
    def __init__(self, name: str, timeout_s: float) -> None:
        self.name = name
        self.timeout_s = timeout_s
        super().__init__(f"Tool {name!r} exceeded its {timeout_s:.1f}s timeout")


# --------------------------------------------------------------------------- domain tools
class SandboxViolationError(ToolError):
    """A tool input tried to escape its sandbox (path traversal, forbidden syntax)."""


class MathSandboxError(ToolError):
    """An expression was rejected or failed inside the math sandbox."""


class ApiError(ToolError):
    """The (mock) REST API returned a non-success response."""

    def __init__(self, status_code: int, message: str) -> None:
        self.status_code = status_code
        super().__init__(f"HTTP {status_code}: {message}")


# --------------------------------------------------------------------------- backend
class BackendError(M05Error):
    """Base class for LLM provider failures."""


class RateLimitedError(BackendError):
    """HTTP 429. ``retry_after_s`` comes from the ``retry-after`` header when present."""

    def __init__(self, message: str, retry_after_s: float | None = None) -> None:
        self.retry_after_s = retry_after_s
        super().__init__(message)


class TransientBackendError(BackendError):
    """5xx / overloaded / network failure: safe to retry with backoff."""


class FatalBackendError(BackendError):
    """4xx other than 429 (bad request, auth, permission): retrying cannot help."""


class ScriptExhaustedError(FatalBackendError):
    """The scripted fake backend ran out of scripted turns."""


class TranscriptProtocolError(FatalBackendError):
    """The message history violates the tool-use protocol (the real API would 400)."""
