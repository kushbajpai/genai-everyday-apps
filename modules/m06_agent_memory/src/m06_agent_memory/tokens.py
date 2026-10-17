"""Token counting behind a Protocol.

Claude's tokenizer is not public: the only exact count comes from
``POST /v1/messages/count_tokens``. Memory bookkeeping runs on every turn, so
we use a cheap, deterministic *estimate* locally and keep a safety margin in
the budget (the condenser triggers at 80%, not 100%).
"""

from __future__ import annotations

import math
from typing import Protocol, runtime_checkable

#: Per-message framing overhead (role markers, separators). Conservative.
MESSAGE_OVERHEAD_TOKENS = 4


@runtime_checkable
class TokenCounter(Protocol):
    def count(self, text: str) -> int:
        """Return an (estimated) token count for ``text``."""
        ...


class HeuristicTokenCounter:
    """~4 characters per token, which over-estimates slightly for English prose.

    Over-estimating is the safe direction: compaction fires a little early
    instead of the request overflowing the window.
    """

    def __init__(self, chars_per_token: float = 4.0) -> None:
        if chars_per_token <= 0:
            raise ValueError("chars_per_token must be positive")
        self._cpt = chars_per_token

    def count(self, text: str) -> int:
        if not text:
            return 0
        return max(1, math.ceil(len(text) / self._cpt))


def message_tokens(counter: TokenCounter, content: str) -> int:
    """Tokens a single chat message occupies, including framing overhead."""
    return counter.count(content) + MESSAGE_OVERHEAD_TOKENS
