"""Trace and result types shared by both agents.

A run is a list of ``CycleRecord`` objects -- one per model call -- each holding
the Thought (reasoning text), the Actions (tool calls) and the Observations
(tool results). This is the ReAct trace, made explicit and serialisable.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .messages import Message, StopReason, Usage
from .registry import ErrorKind


class TerminationReason(StrEnum):
    COMPLETED = "completed"
    MAX_STEPS = "max_steps"
    LOOP_DETECTED = "loop_detected"
    TOO_MANY_ERRORS = "too_many_errors"
    REFUSAL = "refusal"
    MAX_TOKENS = "max_tokens"
    BACKEND_ERROR = "backend_error"
    PROTOCOL_ERROR = "protocol_error"


class ActionRecord(BaseModel):
    """One Action -> Observation pair."""

    model_config = ConfigDict(frozen=True)

    tool_use_id: str
    tool: str
    input: dict[str, Any]
    observation: str
    is_error: bool = False
    error_kind: ErrorKind | None = None
    duration_ms: float = 0.0
    loop_count: int = 1


class CycleRecord(BaseModel):
    """One Thought -> Action(s) -> Observation(s) cycle (one model call)."""

    model_config = ConfigDict(frozen=True)

    step: int
    thoughts: list[str] = Field(default_factory=list)
    actions: list[ActionRecord] = Field(default_factory=list)
    stop_reason: StopReason
    usage: Usage = Field(default_factory=Usage)
    backend_retries: int = 0


class AgentResult(BaseModel):
    status: TerminationReason
    final_answer: str | None = None
    detail: str | None = None
    cycles: list[CycleRecord] = Field(default_factory=list)
    messages: list[Message] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)

    @property
    def steps_used(self) -> int:
        return len(self.cycles)

    @property
    def tool_calls(self) -> list[ActionRecord]:
        return [a for c in self.cycles for a in c.actions]

    @property
    def ok(self) -> bool:
        return self.status is TerminationReason.COMPLETED
