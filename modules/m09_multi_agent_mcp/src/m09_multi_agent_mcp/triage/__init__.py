"""SoftwareBugTriager: a supervised four-agent swarm that turns an issue into a reviewed patch."""

from .agents import AgentError, CodeAnalysisAgent, PatchAgent, ReviewerAgent, TriageAgent, apply_edits
from .models import IssueReport, SwarmOutcome, SwarmRole
from .supervisor import SwarmLimits, SwarmSupervisor

__all__ = [
    "AgentError",
    "CodeAnalysisAgent",
    "IssueReport",
    "PatchAgent",
    "ReviewerAgent",
    "SwarmLimits",
    "SwarmOutcome",
    "SwarmRole",
    "SwarmSupervisor",
    "TriageAgent",
    "apply_edits",
]
