"""Decorator-based tool registry with automatic JSON-Schema extraction.

``@registry.tool`` turns an ordinary, type-annotated Python function into:

1. a Pydantic v2 *arguments model* (built with ``create_model``) that validates
   whatever the LLM sends before your function ever runs;
2. a JSON Schema for the provider's ``tools`` array, with parameter descriptions
   lifted from the Google-style ``Args:`` section of the docstring;
3. a guarded executor that converts *every* failure into a ``ToolOutcome`` the
   agent can hand back to the model as ``is_error: true``.
"""

from __future__ import annotations

import inspect
import json
import logging
import re
import traceback
import typing
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Literal, ParamSpec, TypeVar, overload

from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model
from pydantic.fields import FieldInfo

from .errors import (
    RegistryError,
    ToolArgumentError,
    ToolError,
    ToolExecutionError,
    ToolNotFoundError,
    ToolTimeoutError,
)
from .logging_setup import log_event

logger = logging.getLogger("m05.registry")

P = ParamSpec("P")
R = TypeVar("R")

# The registry produces the first four kinds; agents add the last two (loop control).
ErrorKind = Literal["unknown_tool", "invalid_arguments", "execution_error", "timeout", "duplicate_call", "skipped"]

_TOOL_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_SECTION_ARGS = {"args", "arguments", "parameters", "params"}
_SECTION_OTHER = {"returns", "return", "raises", "yields", "examples", "example", "notes", "note", "see also"}
_PARAM_LINE_RE = re.compile(r"^(?P<name>\w+)\s*(?:\((?P<type>[^)]*)\))?\s*:\s*(?P<desc>.*)$")
# Constraint keywords that strict tool grammars may not support. We keep them enforced
# locally by Pydantic and surface them to the model as prose in the description.
_RELOCATED_KEYWORDS = (
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "minLength",
    "maxLength",
    "pattern",
    "minItems",
    "maxItems",
)


# --------------------------------------------------------------------------- docstrings
def parse_docstring(doc: str | None) -> tuple[str, dict[str, str]]:
    """Split a Google-style docstring into (description, {param: description}).

    The description is every line before the first recognised section header.
    Parameter descriptions may wrap onto indented continuation lines.
    """
    text = inspect.cleandoc(doc or "")
    summary: list[str] = []
    params: dict[str, str] = {}
    section: Literal["summary", "args", "other"] = "summary"
    current: str | None = None
    param_indent: int | None = None

    for line in text.splitlines():
        stripped = line.strip()
        header = stripped[:-1].strip().lower() if stripped.endswith(":") else None
        if header in _SECTION_ARGS:
            section, current, param_indent = "args", None, None
            continue
        if header in _SECTION_OTHER:
            section, current = "other", None
            continue
        if section == "summary":
            summary.append(line)
        elif section == "args":
            if not stripped:
                current = None
                continue
            indent = len(line) - len(line.lstrip())
            match = _PARAM_LINE_RE.match(stripped)
            if match and (param_indent is None or indent <= param_indent):
                param_indent = indent
                current = match.group("name")
                params[current] = match.group("desc").strip()
            elif current is not None:
                params[current] = f"{params[current]} {stripped}".strip()
    description = "\n".join(summary).strip()
    return description, params


# --------------------------------------------------------------------------- schema
def _strip_titles(node: Any) -> Any:
    """Remove Pydantic's auto-generated ``title`` keys (noise tokens for the model)."""
    if isinstance(node, dict):
        out: dict[str, Any] = {}
        for key, value in node.items():
            if key == "title" and isinstance(value, str):
                continue
            if key in ("properties", "$defs", "definitions") and isinstance(value, dict):
                out[key] = {name: _strip_titles(sub) for name, sub in value.items()}
            else:
                out[key] = _strip_titles(value)
        return out
    if isinstance(node, list):
        return [_strip_titles(item) for item in node]
    return node


def _strictify(node: Any) -> Any:
    """Make a schema strict-mode friendly.

    * every object node gets ``additionalProperties: false``;
    * constraint keywords are moved into the description text.
    """
    if isinstance(node, list):
        return [_strictify(item) for item in node]
    if not isinstance(node, dict):
        return node
    out: dict[str, Any] = {}
    notes: list[str] = []
    for key, value in node.items():
        if key in _RELOCATED_KEYWORDS:
            notes.append(f"{key}={value}")
            continue
        if key in ("properties", "$defs", "definitions") and isinstance(value, dict):
            out[key] = {name: _strictify(sub) for name, sub in value.items()}
        else:
            out[key] = _strictify(value)
    if out.get("type") == "object" or "properties" in out:
        out["additionalProperties"] = False
    if notes:
        suffix = f"(constraints: {', '.join(notes)})"
        out["description"] = f"{out['description']} {suffix}" if out.get("description") else suffix
    return out


def _annotated_has_description(annotation: Any) -> bool:
    if typing.get_origin(annotation) is typing.Annotated:
        return any(isinstance(m, FieldInfo) and m.description for m in typing.get_args(annotation)[1:])
    return False


def _camel(name: str) -> str:
    return "".join(part.capitalize() for part in re.split(r"[_\-]", name) if part)


# --------------------------------------------------------------------------- data types
class ToolOutcome(BaseModel):
    """Result of one tool invocation. Never raised -- always returned."""

    model_config = ConfigDict(frozen=True)

    name: str
    content: str
    is_error: bool = False
    error_kind: ErrorKind | None = None
    traceback: str | None = None
    duration_ms: float = 0.0


@dataclass(frozen=True, slots=True)
class RegisteredTool:
    name: str
    description: str
    func: Callable[..., Any]
    args_model: type[BaseModel]
    input_schema: dict[str, Any]
    strict: bool = True
    timeout_s: float | None = 10.0

    def to_anthropic(self) -> dict[str, Any]:
        spec: dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }
        if self.strict:
            spec["strict"] = True
        return spec

    def parse_arguments(self, raw: Mapping[str, Any] | str) -> BaseModel:
        """Validate model-produced arguments. Accepts a dict or a JSON string."""
        if isinstance(raw, str):
            try:
                raw = json.loads(raw) if raw.strip() else {}
            except json.JSONDecodeError as exc:
                detail = f"arguments are not valid JSON: {exc.msg} at pos {exc.pos}"
                raise ToolArgumentError(self.name, [detail]) from exc
        if not isinstance(raw, Mapping):
            raise ToolArgumentError(self.name, [f"arguments must be a JSON object, got {type(raw).__name__}"])
        try:
            return self.args_model.model_validate(dict(raw))
        except ValidationError as exc:
            details = [
                f"{'.'.join(str(p) for p in err['loc']) or '<root>'}: {err['msg']} (got {err.get('input')!r})"
                for err in exc.errors(include_url=False)
            ]
            raise ToolArgumentError(self.name, details) from exc


@dataclass
class ToolRegistry:
    """Owns tool definitions and executes them safely.

    Args:
        max_output_chars: Tool output longer than this is truncated with a marker,
            protecting the context window from a 50 MB log file.
        max_workers: Size of the worker pool used for timeouts and parallel calls.
    """

    max_output_chars: int = 8_000
    max_workers: int = 8
    _tools: dict[str, RegisteredTool] = field(default_factory=dict, init=False)
    _workers: ThreadPoolExecutor | None = field(default=None, init=False, repr=False)
    _fanout: ThreadPoolExecutor | None = field(default=None, init=False, repr=False)

    # ------------------------------------------------------------------ registration
    @overload
    def tool(self, func: Callable[P, R], /) -> Callable[P, R]: ...

    @overload
    def tool(
        self,
        func: None = None,
        /,
        *,
        name: str | None = None,
        strict: bool = True,
        timeout_s: float | None = 10.0,
    ) -> Callable[[Callable[P, R]], Callable[P, R]]: ...

    def tool(
        self,
        func: Callable[P, R] | None = None,
        /,
        *,
        name: str | None = None,
        strict: bool = True,
        timeout_s: float | None = 10.0,
    ) -> Callable[P, R] | Callable[[Callable[P, R]], Callable[P, R]]:
        """Decorator. Usable bare (``@registry.tool``) or configured (``@registry.tool(name=...)``).

        The decorated function is returned unchanged so it stays directly callable
        and unit-testable.
        """

        def decorator(fn: Callable[P, R]) -> Callable[P, R]:
            self.register(fn, name=name, strict=strict, timeout_s=timeout_s)
            return fn

        return decorator(func) if func is not None else decorator

    def register(
        self,
        func: Callable[..., Any],
        *,
        name: str | None = None,
        description: str | None = None,
        strict: bool = True,
        timeout_s: float | None = 10.0,
    ) -> RegisteredTool:
        tool_name = name or func.__name__
        if not _TOOL_NAME_RE.match(tool_name):
            raise RegistryError(f"tool name {tool_name!r} must match {_TOOL_NAME_RE.pattern}")
        if tool_name in self._tools:
            raise RegistryError(f"tool {tool_name!r} is already registered")
        if inspect.iscoroutinefunction(func):
            raise RegistryError(f"tool {tool_name!r} is async; this registry executes sync callables")

        doc_description, doc_params = parse_docstring(inspect.getdoc(func))
        final_description = (description or doc_description).strip()
        if not final_description:
            raise RegistryError(f"tool {tool_name!r} needs a docstring: the description is the model's only manual")

        try:
            hints = typing.get_type_hints(func, include_extras=True)
        except NameError as exc:
            raise RegistryError(f"tool {tool_name!r} has unresolvable annotations: {exc}") from exc

        fields: dict[str, Any] = {}
        for pname, param in inspect.signature(func).parameters.items():
            if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                raise RegistryError(f"tool {tool_name!r}: *args/**kwargs cannot be described by a schema")
            if param.kind is inspect.Parameter.POSITIONAL_ONLY:
                raise RegistryError(f"tool {tool_name!r}: positional-only parameter {pname!r} is not callable by name")
            if pname not in hints:
                raise RegistryError(f"tool {tool_name!r}: parameter {pname!r} needs a type annotation")
            annotation = hints[pname]
            default = ... if param.default is inspect.Parameter.empty else param.default
            doc = doc_params.get(pname)
            if doc and not _annotated_has_description(annotation):
                fields[pname] = (annotation, Field(default, description=doc))
            else:
                fields[pname] = (annotation, default)

        args_model = create_model(  # type: ignore[call-overload]
            f"{_camel(tool_name)}Arguments",
            __config__=ConfigDict(extra="forbid"),
            **fields,
        )
        schema = _strip_titles(args_model.model_json_schema())
        if strict:
            schema = _strictify(schema)
        tool = RegisteredTool(
            name=tool_name,
            description=final_description,
            func=func,
            args_model=args_model,
            input_schema=schema,
            strict=strict,
            timeout_s=timeout_s,
        )
        self._tools[tool_name] = tool
        log_event(logger, "tool_registered", tool=tool_name, strict=strict, params=list(fields))
        return tool

    # ------------------------------------------------------------------ queries
    @property
    def names(self) -> list[str]:
        return sorted(self._tools)

    def get(self, name: str) -> RegisteredTool:
        try:
            return self._tools[name]
        except KeyError:
            raise ToolNotFoundError(name, self.names) from None

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def specs(self) -> list[dict[str, Any]]:
        """Tool definitions in Anthropic format, sorted by name for prompt-cache stability."""
        return [self._tools[n].to_anthropic() for n in self.names]

    # ------------------------------------------------------------------ execution
    def invoke(self, name: str, raw_input: Mapping[str, Any] | str) -> ToolOutcome:
        """Validate and execute one call. Never raises for model-caused failures."""
        start = perf_counter()

        def outcome(content: str, *, kind: ErrorKind | None = None, tb: str | None = None) -> ToolOutcome:
            return ToolOutcome(
                name=name,
                content=content,
                is_error=kind is not None,
                error_kind=kind,
                traceback=tb,
                duration_ms=round((perf_counter() - start) * 1000, 3),
            )

        try:
            tool = self.get(name)
        except ToolNotFoundError as exc:
            return outcome(str(exc), kind="unknown_tool")
        try:
            args = tool.parse_arguments(raw_input)
        except ToolArgumentError as exc:
            return outcome(str(exc), kind="invalid_arguments")
        try:
            result = self._execute(tool, args)
        except ToolTimeoutError as exc:
            return outcome(str(exc), kind="timeout")
        except ToolExecutionError as exc:
            return outcome(str(exc), kind="execution_error", tb=exc.traceback_text)
        except ToolError as exc:
            # A deliberate, model-facing error raised by the tool itself (e.g. sandbox violation).
            return outcome(f"{type(exc).__name__}: {exc}", kind="execution_error")
        return outcome(self._render(result))

    def invoke_many(self, calls: Sequence[tuple[str, Mapping[str, Any] | str]]) -> list[ToolOutcome]:
        """Execute independent calls concurrently; results keep the input order."""
        if len(calls) <= 1:
            return [self.invoke(n, a) for n, a in calls]
        pool = self._fanout_pool()
        futures = [pool.submit(self.invoke, n, a) for n, a in calls]
        return [f.result() for f in futures]

    def _execute(self, tool: RegisteredTool, args: BaseModel) -> Any:
        kwargs = {k: getattr(args, k) for k in type(args).model_fields}
        if tool.timeout_s is None:
            return self._call(tool, kwargs)
        future = self._worker_pool().submit(self._call, tool, kwargs)
        try:
            return future.result(timeout=tool.timeout_s)
        except FutureTimeout:
            # Python threads cannot be killed; the call is abandoned, not stopped.
            future.cancel()
            raise ToolTimeoutError(tool.name, tool.timeout_s) from None

    @staticmethod
    def _call(tool: RegisteredTool, kwargs: dict[str, Any]) -> Any:
        try:
            return tool.func(**kwargs)
        except ToolError:
            raise
        except Exception as exc:  # noqa: BLE001 - every tool failure becomes data for the model
            # Drop this wrapper frame: the model only needs the frames inside the tool.
            tb = exc.__traceback__.tb_next if exc.__traceback__ is not None else None
            text = "".join(traceback.format_exception(type(exc), exc, tb or exc.__traceback__))
            raise ToolExecutionError(tool.name, exc, text) from exc

    def _render(self, result: Any) -> str:
        if isinstance(result, str):
            text = result
        elif isinstance(result, BaseModel):
            text = result.model_dump_json()
        else:
            text = json.dumps(result, default=str, ensure_ascii=False)
        if len(text) > self.max_output_chars:
            dropped = len(text) - self.max_output_chars
            text = f"{text[: self.max_output_chars]}\n...[truncated {dropped} chars]"
        return text

    def _worker_pool(self) -> ThreadPoolExecutor:
        if self._workers is None:
            self._workers = ThreadPoolExecutor(max_workers=self.max_workers, thread_name_prefix="m05-tool")
        return self._workers

    def _fanout_pool(self) -> ThreadPoolExecutor:
        if self._fanout is None:
            self._fanout = ThreadPoolExecutor(max_workers=self.max_workers, thread_name_prefix="m05-fanout")
        return self._fanout

    def close(self) -> None:
        for pool in (self._workers, self._fanout):
            if pool is not None:
                pool.shutdown(wait=False, cancel_futures=True)
        self._workers = self._fanout = None

    def __enter__(self) -> ToolRegistry:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
