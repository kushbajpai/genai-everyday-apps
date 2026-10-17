"""Tool registry: schema extraction from signatures/docstrings and guarded execution."""

from __future__ import annotations

import time
from collections.abc import Iterator
from enum import StrEnum
from typing import Annotated, Literal

import pytest
from pydantic import BaseModel, Field

from m05_react_tool_calling import RegistryError, ToolRegistry, parse_docstring
from m05_react_tool_calling.errors import SandboxViolationError


class Priority(StrEnum):
    LOW = "low"
    HIGH = "high"


class Ticket(BaseModel):
    id: int
    title: str


def test_parse_docstring_google_style_with_continuation() -> None:
    doc = """Create a ticket.

    Longer explanation line.

    Args:
        title (str): Short summary
            that wraps onto a second line.
        priority: How urgent it is.

    Returns:
        The ticket.
    """
    description, params = parse_docstring(doc)
    assert description == "Create a ticket.\n\nLonger explanation line."
    assert params == {"title": "Short summary that wraps onto a second line.", "priority": "How urgent it is."}


def test_schema_extracted_from_signature_and_docstring() -> None:
    reg = ToolRegistry()

    @reg.tool
    def create_ticket(
        title: str,
        priority: Priority = Priority.LOW,
        labels: list[str] | None = None,
        estimate_h: Annotated[float, Field(ge=0, le=40, description="Hours of work.")] = 1.0,
        channel: Literal["email", "chat"] = "email",
    ) -> Ticket:
        """Create a support ticket.

        Args:
            title: One-line summary.
            priority: Urgency level.
            labels: Free-form tags.
            estimate_h: Ignored because Annotated already describes it.
            channel: Where the request came from.
        """
        return Ticket(id=1, title=title)

    spec = reg.specs()[0]
    assert spec["name"] == "create_ticket"
    assert spec["description"] == "Create a support ticket."
    assert spec["strict"] is True
    schema = spec["input_schema"]
    assert schema["type"] == "object"
    assert schema["additionalProperties"] is False
    assert schema["required"] == ["title"]
    props = schema["properties"]
    assert props["title"] == {"type": "string", "description": "One-line summary."}
    assert props["channel"]["enum"] == ["email", "chat"]
    assert props["estimate_h"]["description"].startswith("Hours of work.")
    assert "minimum=0" in props["estimate_h"]["description"]  # relocated constraint
    assert "minimum" not in props["estimate_h"]
    assert "title" not in str(schema.get("$defs", {}))  # titles stripped everywhere
    assert "Priority" in schema["$defs"]
    # decorated function is still directly callable
    assert create_ticket("x").title == "x"


def test_non_strict_keeps_constraints() -> None:
    reg = ToolRegistry()

    @reg.tool(strict=False, name="pick")
    def choose(n: Annotated[int, Field(ge=1)]) -> int:
        """Pick n."""
        return n

    spec = reg.specs()[0]
    assert "strict" not in spec
    assert spec["input_schema"]["properties"]["n"]["minimum"] == 1


def test_registration_requires_docstring() -> None:
    reg = ToolRegistry()

    def no_doc(x: int) -> int:
        return x

    with pytest.raises(RegistryError, match="needs a docstring"):
        reg.register(no_doc)


def test_registration_rejects_bad_signatures() -> None:
    reg = ToolRegistry()

    def untyped(x):  # type: ignore[no-untyped-def]
        """Doc."""
        return x

    def varargs(*items: int) -> int:
        """Doc."""
        return sum(items)

    def posonly(x: int, /) -> int:
        """Doc."""
        return x

    async def coro(x: int) -> int:
        """Doc."""
        return x

    with pytest.raises(RegistryError, match="type annotation"):
        reg.register(untyped)
    with pytest.raises(RegistryError, match=r"\*args"):
        reg.register(varargs)
    with pytest.raises(RegistryError, match="positional-only"):
        reg.register(posonly)
    with pytest.raises(RegistryError, match="async"):
        reg.register(coro)
    with pytest.raises(RegistryError, match="must match"):
        reg.register(lambda: 1, name="bad name!", description="d")


def test_duplicate_name_rejected() -> None:
    reg = ToolRegistry()

    def ping() -> str:
        """Ping."""
        return "pong"

    reg.register(ping)
    with pytest.raises(RegistryError, match="already registered"):
        reg.register(ping)


@pytest.fixture
def reg() -> Iterator[ToolRegistry]:
    registry = ToolRegistry(max_output_chars=50)

    @registry.tool
    def add(a: int, b: int = 0) -> int:
        """Add two integers."""
        return a + b

    @registry.tool
    def explode(reason: str) -> str:
        """Always fails."""
        raise RuntimeError(f"boom: {reason}")

    @registry.tool
    def deny(path: str) -> str:
        """Raises a model-facing ToolError."""
        raise SandboxViolationError(f"escape attempt {path}")

    @registry.tool(timeout_s=0.05)
    def slow() -> str:
        """Sleeps too long."""
        time.sleep(0.5)
        return "late"

    @registry.tool
    def big() -> str:
        """Returns a lot of text."""
        return "x" * 500

    @registry.tool
    def ticket() -> Ticket:
        """Returns a model."""
        return Ticket(id=7, title="t")

    yield registry
    registry.close()


def test_invoke_success_and_rendering(reg: ToolRegistry) -> None:
    out = reg.invoke("add", {"a": 2, "b": 3})
    assert (out.content, out.is_error, out.error_kind) == ("5", False, None)
    assert reg.invoke("ticket", {}).content == '{"id":7,"title":"t"}'
    assert reg.invoke("add", '{"a": 1}').content == "1"  # JSON-string arguments accepted


def test_invoke_unknown_tool(reg: ToolRegistry) -> None:
    out = reg.invoke("subtract", {"a": 1})
    assert out.is_error and out.error_kind == "unknown_tool"
    assert "Available tools: add, big, deny, explode, slow, ticket" in out.content


@pytest.mark.parametrize(
    "raw, fragment",
    [
        ({"a": "two"}, "a: Input should be a valid integer"),
        ({}, "a: Field required"),
        ({"a": 1, "c": 2}, "c: Extra inputs are not permitted"),
        ('{"a": 1', "not valid JSON"),
        ("[1, 2]", "must be a JSON object"),
    ],
)
def test_invoke_malformed_arguments(reg: ToolRegistry, raw: object, fragment: str) -> None:
    out = reg.invoke("add", raw)  # type: ignore[arg-type]
    assert out.is_error and out.error_kind == "invalid_arguments"
    assert fragment in out.content


def test_invoke_exception_captures_traceback(reg: ToolRegistry) -> None:
    out = reg.invoke("explode", {"reason": "disk"})
    assert out.is_error and out.error_kind == "execution_error"
    assert "RuntimeError: boom: disk" in out.content
    assert out.traceback is not None
    assert "in explode" in out.traceback
    assert "in _call" not in out.traceback  # wrapper frame trimmed


def test_invoke_tool_error_has_no_traceback(reg: ToolRegistry) -> None:
    out = reg.invoke("deny", {"path": "../x"})
    assert out.is_error and out.error_kind == "execution_error"
    assert out.content.startswith("SandboxViolationError: escape attempt")
    assert out.traceback is None


def test_invoke_timeout(reg: ToolRegistry) -> None:
    out = reg.invoke("slow", {})
    assert out.is_error and out.error_kind == "timeout"
    assert "exceeded its" in out.content


def test_output_truncation(reg: ToolRegistry) -> None:
    out = reg.invoke("big", {})
    assert out.content.startswith("x" * 50)
    assert out.content.endswith("[truncated 450 chars]")


def test_invoke_many_preserves_order(reg: ToolRegistry) -> None:
    outs = reg.invoke_many([("add", {"a": 1}), ("nope", {}), ("add", {"a": 2, "b": 2})])
    assert [o.content for o in (outs[0], outs[2])] == ["1", "4"]
    assert outs[1].error_kind == "unknown_tool"


def test_specs_sorted_and_names(reg: ToolRegistry) -> None:
    assert [s["name"] for s in reg.specs()] == reg.names == sorted(reg.names)
    assert "add" in reg and len(reg) == 6
