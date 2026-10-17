"""Typed contracts exchanged between Planner, Coder and Critic."""

from __future__ import annotations

import json
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

IDENTIFIER_PATTERN = r"^[a-z_][a-z0-9_]*$"


class AlgorithmProblem(BaseModel):
    """A task for the reflection loop. ``acceptance_tests`` is trusted pytest source."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(pattern=IDENTIFIER_PATTERN)
    statement: str = Field(min_length=20)
    entrypoints: list[str] = Field(min_length=1)
    acceptance_tests: str = Field(min_length=20)


# ---------------------------------------------------------------- planner
class FunctionExample(BaseModel):
    """A concrete I/O example. JSON strings keep the schema provider-friendly."""

    args_json: str = Field(description='JSON array of positional args, e.g. "[[1, 2, 3], 2]"')
    expected_json: str | None = Field(default=None, description="JSON of the return value; null when raises is set")
    raises: str | None = Field(default=None, description="Builtin exception name expected, e.g. ValueError")

    @model_validator(mode="after")
    def _check(self) -> FunctionExample:
        args = json.loads(self.args_json)
        if not isinstance(args, list):
            raise ValueError("args_json must decode to a JSON array")
        if (self.expected_json is None) == (self.raises is None):
            raise ValueError("exactly one of expected_json / raises must be set")
        if self.expected_json is not None:
            json.loads(self.expected_json)
        if self.raises is not None and not self.raises.isidentifier():
            raise ValueError(f"raises must be an exception class name, got {self.raises!r}")
        return self


class FunctionSpec(BaseModel):
    name: str = Field(pattern=IDENTIFIER_PATTERN)
    signature: str = Field(description="Full typed signature, e.g. 'def f(xs: list[int], k: int) -> list[int]'")
    purpose: str
    requirements: list[str] = Field(min_length=1)
    edge_cases: list[str] = Field(default_factory=list)
    examples: list[FunctionExample] = Field(default_factory=list)

    @field_validator("signature")
    @classmethod
    def _signature_names_function(cls, value: str) -> str:
        if not value.strip().startswith("def "):
            raise ValueError("signature must start with 'def '")
        return value.strip()


class CodePlan(BaseModel):
    summary: str
    functions: list[FunctionSpec] = Field(min_length=1, max_length=8)
    algorithm_notes: str = Field(description="Chosen approach and target complexity")


# ---------------------------------------------------------------- coder
class CodeDraft(BaseModel):
    module_code: str = Field(min_length=1, description="Complete contents of solution.py")
    rationale: str = Field(description="What changed in this revision and why")
    addressed_feedback: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------- critic
class Severity(StrEnum):
    ERROR = "error"
    WARNING = "warning"


class StaticFinding(BaseModel):
    source: Literal["ast", "ruff"]
    code: str
    message: str
    line: int | None = None
    severity: Severity


class TestFailure(BaseModel):
    __test__ = False  # stop pytest from collecting this model as a test class

    test_name: str
    origin: Literal["acceptance", "plan_example", "collection"]
    kind: str = Field(description="Exception type, e.g. IndexError or AssertionError")
    message: str
    traceback_tail: str = ""


class TestRunReport(BaseModel):
    __test__ = False

    executed: bool
    passed: int = 0
    failed: int = 0
    errors: int = 0
    timed_out: bool = False
    failures: list[TestFailure] = Field(default_factory=list)
    stderr_tail: str = ""

    @property
    def total(self) -> int:
        return self.passed + self.failed + self.errors

    @property
    def all_passed(self) -> bool:
        return self.executed and not self.timed_out and self.failed == 0 and self.errors == 0 and self.passed > 0


class CheckReport(BaseModel):
    syntax_ok: bool
    static_findings: list[StaticFinding] = Field(default_factory=list)
    lint_backend: Literal["ruff", "ast-only"]
    tests: TestRunReport

    @property
    def blocking_findings(self) -> list[StaticFinding]:
        return [f for f in self.static_findings if f.severity is Severity.ERROR]

    @property
    def score(self) -> float:
        """0..1 progress signal used for best-so-far tracking."""
        if not self.syntax_ok or self.blocking_findings:
            return 0.0
        if self.tests.total == 0:
            return 0.0
        return round(self.tests.passed / self.tests.total, 4)


class RevisionFeedback(BaseModel):
    """What the critic LLM (or the deterministic fallback) tells the coder."""

    root_cause: str
    revision_instructions: list[str] = Field(min_length=1)
    reflection: str = Field(description="One-sentence lesson to remember across iterations")


class Critique(BaseModel):
    passed: bool
    report: CheckReport
    feedback: RevisionFeedback | None = None


# ---------------------------------------------------------------- loop
class StopReason(StrEnum):
    PASSED = "passed"
    MAX_ITERATIONS = "max_iterations"
    STAGNATED = "stagnated"
    LLM_FAILURE = "llm_failure"


class IterationRecord(BaseModel):
    iteration: int
    code: str
    code_sha256: str
    rationale: str
    critique: Critique


class ReflectionResult(BaseModel):
    problem: str
    plan: CodePlan | None
    stop_reason: StopReason
    iterations: list[IterationRecord]
    best_iteration: int | None
    final_code: str | None
    reflections: list[str]
    error: str | None = None

    @property
    def succeeded(self) -> bool:
        return self.stop_reason is StopReason.PASSED
