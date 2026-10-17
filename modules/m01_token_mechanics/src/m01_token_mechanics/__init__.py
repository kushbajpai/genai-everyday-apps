"""Module 1 -- Anatomy of Foundation Models, Token Mechanics & API Interfaces.

Public surface:

* :mod:`.tokenizers` -- tiktoken adapter, self-trained byte-level BPE fallback, WordPiece.
* :mod:`.sampling` -- exact local simulation of temperature / top-k / top-p / penalties.
* :mod:`.sse` -- incremental SSE decoder and Messages-API stream accumulator.
* :mod:`.client` -- raw ``httpx`` client for ``/v1/messages`` and ``count_tokens``.
* :mod:`.token_calculator` -- token counts, Decimal cost breakdown, TTFT / tokens-per-second.
* :mod:`.budget` -- ``TokenBudgetManager`` context-budgeting middleware.
"""

from __future__ import annotations

from .budget import (
    BudgetConfig,
    BudgetError,
    BudgetLedger,
    BudgetRequest,
    BudgetResult,
    InvalidConversationError,
    OversizedTurnError,
    SystemPromptOverflowError,
    TokenBudgetManager,
)
from .client import (
    AnthropicHTTPClient,
    APIStatusError,
    MessagesRequest,
    RetryExhaustedError,
    RetryPolicy,
    StreamResult,
)
from .messages import Message, MessageResponse, TextBlock, ToolResultBlock, ToolUseBlock, Usage
from .sampling import DecodingConfig, decode_distribution, shannon_entropy, softmax, sweep
from .token_calculator import (
    OPUS_5_5_PRICING,
    CostBreakdown,
    LatencyMetrics,
    ModelPricing,
    TimingMarks,
    TokenCalculator,
    compute_cost,
    compute_latency,
)
from .tokenizers import ByteLevelBPE, Tokenizer, WordPieceTokenizer, get_tokenizer

__all__ = [
    "OPUS_5_5_PRICING",
    "APIStatusError",
    "AnthropicHTTPClient",
    "BudgetConfig",
    "BudgetError",
    "BudgetLedger",
    "BudgetRequest",
    "BudgetResult",
    "ByteLevelBPE",
    "CostBreakdown",
    "DecodingConfig",
    "InvalidConversationError",
    "LatencyMetrics",
    "Message",
    "MessageResponse",
    "MessagesRequest",
    "ModelPricing",
    "OversizedTurnError",
    "RetryExhaustedError",
    "RetryPolicy",
    "StreamResult",
    "SystemPromptOverflowError",
    "TextBlock",
    "TimingMarks",
    "TokenBudgetManager",
    "TokenCalculator",
    "Tokenizer",
    "ToolResultBlock",
    "ToolUseBlock",
    "Usage",
    "WordPieceTokenizer",
    "compute_cost",
    "compute_latency",
    "decode_distribution",
    "get_tokenizer",
    "shannon_entropy",
    "softmax",
    "sweep",
]

__version__ = "1.0.0"
