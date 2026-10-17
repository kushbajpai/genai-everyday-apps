"""Self-reflecting code generator: Planner -> Coder -> Critic (sandboxed) loop."""

from .agents import CoderAgent, PlannerAgent, PlanningError
from .critic import CodeCritic, deterministic_feedback
from .loop import ReflectionLoop, build_loop
from .models import (
    AlgorithmProblem,
    CodeDraft,
    CodePlan,
    Critique,
    ReflectionResult,
    StopReason,
)
from .problems import PROBLEMS, get_problem
from .sandbox import NetworkIsolation, SandboxLimits, SubprocessSandbox

__all__ = [
    "PROBLEMS",
    "AlgorithmProblem",
    "CodeCritic",
    "CodeDraft",
    "CodePlan",
    "CoderAgent",
    "Critique",
    "NetworkIsolation",
    "PlannerAgent",
    "PlanningError",
    "ReflectionLoop",
    "ReflectionResult",
    "SandboxLimits",
    "StopReason",
    "SubprocessSandbox",
    "build_loop",
    "deterministic_feedback",
    "get_problem",
]
