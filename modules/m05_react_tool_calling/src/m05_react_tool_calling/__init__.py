"""Module 5 - Native Tool Calling & the ReAct loop, implemented without agent frameworks."""

from .backends import AnthropicBackend, LLMBackend, ScriptedBackend, thought, tool_call, turn
from .errors import (
    BackendError,
    FatalBackendError,
    RateLimitedError,
    RegistryError,
    ToolError,
    TranscriptProtocolError,
    TransientBackendError,
)
from .logging_setup import JsonLinesFormatter, configure_logging, log_event
from .messages import (
    Message,
    ModelRequest,
    ModelTurn,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
    Usage,
    validate_transcript,
)
from .react_agent import ReActAgent, ReActConfig
from .registry import RegisteredTool, ToolOutcome, ToolRegistry, parse_docstring
from .resilient_agent import ResilientConfig, ResilientToolAgent, call_fingerprint
from .results import ActionRecord, AgentResult, CycleRecord, TerminationReason

__all__ = [
    "ActionRecord",
    "AgentResult",
    "AnthropicBackend",
    "BackendError",
    "CycleRecord",
    "FatalBackendError",
    "JsonLinesFormatter",
    "LLMBackend",
    "Message",
    "ModelRequest",
    "ModelTurn",
    "RateLimitedError",
    "ReActAgent",
    "ReActConfig",
    "RegisteredTool",
    "RegistryError",
    "ResilientConfig",
    "ResilientToolAgent",
    "ScriptedBackend",
    "TerminationReason",
    "TextBlock",
    "ThinkingBlock",
    "ToolError",
    "ToolOutcome",
    "ToolRegistry",
    "ToolResultBlock",
    "ToolUseBlock",
    "TranscriptProtocolError",
    "TransientBackendError",
    "Usage",
    "call_fingerprint",
    "configure_logging",
    "log_event",
    "parse_docstring",
    "thought",
    "tool_call",
    "turn",
    "validate_transcript",
]
