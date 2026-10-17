"""Exception hierarchy for the guardrail / gateway stack.

Every error raised by this package derives from :class:`LLMOpsError`, so callers can
catch one base class at the boundary (an HTTP handler, a queue consumer) and map it to
a response without swallowing unrelated bugs such as ``KeyError``.
"""

from __future__ import annotations


class LLMOpsError(Exception):
    """Base class for all errors raised by this package."""


class LLMError(LLMOpsError):
    """The LLM backend failed (transport error, API status error, unusable response)."""

    def __init__(self, message: str, *, status_code: int | None = None, retryable: bool = False) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


class ToolError(LLMOpsError):
    """Base class for tool execution failures."""


class ToolNotPermittedError(ToolError):
    """The agent asked for a tool that is not on its allowlist."""


class ToolApprovalRequiredError(ToolError):
    """A privileged tool was requested and the human-approval policy denied it."""


class ToolArgumentError(ToolError):
    """Tool arguments failed schema validation."""


class RateLimitExceeded(LLMOpsError):
    """A tenant exceeded its request rate."""

    def __init__(self, tenant_id: str, retry_after_s: float) -> None:
        super().__init__(f"rate limit exceeded for tenant {tenant_id!r}; retry after {retry_after_s:.3f}s")
        self.tenant_id = tenant_id
        self.retry_after_s = retry_after_s


class BudgetExceeded(LLMOpsError):
    """A tenant does not have enough monthly token budget left for this request."""

    def __init__(self, tenant_id: str, requested: int, remaining: int) -> None:
        super().__init__(
            f"monthly token budget exhausted for tenant {tenant_id!r}: requested {requested}, remaining {remaining}"
        )
        self.tenant_id = tenant_id
        self.requested = requested
        self.remaining = remaining


class UnknownTenantError(LLMOpsError):
    """The request names a tenant the gateway has no configuration for."""
