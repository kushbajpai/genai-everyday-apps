"""Shared helpers for the Module 5 lab scripts (path setup, backend choice, trace printing)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
MODULE_DIR = LAB_DIR.parent
SANDBOX_ROOT = LAB_DIR / "sandbox"

if str(MODULE_DIR / "src") not in sys.path:
    sys.path.insert(0, str(MODULE_DIR / "src"))

from m05_react_tool_calling import AgentResult, AnthropicBackend, LLMBackend  # noqa: E402
from m05_react_tool_calling.errors import FatalBackendError  # noqa: E402


def one_line(text: str, limit: int = 110) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."


def live_backend_or_exit(effort: str, refusal_fallback: bool) -> LLMBackend:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("error: --live needs ANTHROPIC_API_KEY in the environment (or run without --live).", file=sys.stderr)
        raise SystemExit(2)
    try:
        return AnthropicBackend(effort=effort, refusal_fallback=refusal_fallback)  # type: ignore[arg-type]
    except FatalBackendError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc


def print_trace(result: AgentResult, title: str, *, full_errors: bool = False) -> None:
    print(f"=== {title} ===")
    for cycle in result.cycles:
        retry = f" (after {cycle.backend_retries} backend retr{'y' if cycle.backend_retries == 1 else 'ies'})" if cycle.backend_retries else ""
        print(f"[step {cycle.step}] stop_reason={cycle.stop_reason}{retry}")
        for t in cycle.thoughts:
            print(f"  thought     : {one_line(t)}")
        for a in cycle.actions:
            print(f"  action      : {a.tool} {json.dumps(a.input, sort_keys=True)}")
            tag = f"ERROR/{a.error_kind}" if a.is_error else "ok"
            if a.is_error and full_errors:
                print(f"  observation : [{tag}]")
                for line in a.observation.splitlines():
                    print(f"      | {line}")
            else:
                print(f"  observation : [{tag}] {one_line(a.observation)}")
    print("=== Result ===")
    errors = sum(1 for a in result.tool_calls if a.is_error)
    print(f"status      : {result.status.value}")
    print(f"steps       : {result.steps_used} | tool calls: {len(result.tool_calls)} | tool errors: {errors}")
    if result.detail:
        print(f"detail      : {result.detail}")
    print(f"answer      : {result.final_answer if result.final_answer is not None else '(none)'}")
