"""TokenBudgetManager: context-budgeting middleware for chat requests.

Contract
--------
* **Zero-loss system prompt.** The system prompt and tool definitions are
  never truncated or dropped. If they cannot fit next to the reserved output
  budget, the manager raises :class:`SystemPromptOverflowError`.
* **Reserved budget.** ``max_output_tokens``, ``json_overhead_tokens`` and a
  safety margin are subtracted *before* any history is admitted.
* **Pair integrity.** An assistant message containing ``tool_use`` and the
  user message carrying the matching ``tool_result`` blocks form one atomic
  unit: both are kept or both are dropped. Orphans are never produced.
* **Recency.** History is kept as a contiguous *suffix* of the conversation
  (optionally plus a pinned first user turn); the newest unit is mandatory.
* **Valid shape.** If the kept suffix begins with an assistant message, a short
  user "elision notice" is inserted so the request still starts with ``user``.
* **Speed.** After per-string token counts are cached, a decision over a few
  hundred messages takes well under 2 ms (linear scan, no re-tokenization).
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .messages import Message, TextBlock, ToolResultBlock, ToolUseBlock, canonical_json
from .tokenizers import Tokenizer

__all__ = [
    "BudgetConfig",
    "BudgetError",
    "BudgetLedger",
    "BudgetRequest",
    "BudgetResult",
    "InvalidConversationError",
    "OversizedTurnError",
    "SystemPromptOverflowError",
    "TokenBudgetManager",
]

logger = logging.getLogger(__name__)

DEFAULT_ELISION_NOTICE = "[Earlier conversation turns were omitted to fit the context window.]"
_TRUNCATION_MARKER = "\n[... truncated {n} tokens to fit the context window ...]\n"


# ---------------------------------------------------------------------- errors
class BudgetError(ValueError):
    """Base class for all budgeting failures."""


class SystemPromptOverflowError(BudgetError):
    """Fixed costs (system + tools + reserves) exceed the context window."""

    def __init__(self, fixed_tokens: int, context_window: int) -> None:
        super().__init__(
            f"system prompt, tools and reserves need {fixed_tokens} tokens but the "
            f"context window is {context_window}; refusing to truncate the system prompt"
        )
        self.fixed_tokens = fixed_tokens
        self.context_window = context_window


class OversizedTurnError(BudgetError):
    """The newest (mandatory) turn alone does not fit in the history budget."""

    def __init__(self, required: int, available: int) -> None:
        super().__init__(f"latest turn needs {required} tokens; only {available} available")
        self.required = required
        self.available = available


class InvalidConversationError(BudgetError):
    """The message list violates the Messages API conversation grammar."""


# ---------------------------------------------------------------------- models
class BudgetConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    context_window: int = Field(default=1_000_000, gt=0)
    max_output_tokens: int = Field(default=4_096, ge=1)
    json_overhead_tokens: int = Field(default=256, ge=0,
                                      description="schema + JSON envelope reserve")
    safety_margin_ratio: float = Field(default=0.02, ge=0.0, lt=0.5,
                                       description="headroom for local-vs-real tokenizer drift")
    per_message_overhead: int = Field(default=4, ge=0)
    estimate_multiplier: float = Field(default=1.0, gt=0.0)
    pin_first_user_turn: bool = False
    oversized_turn_policy: Literal["error", "truncate"] = "error"
    elision_notice: str = Field(default=DEFAULT_ELISION_NOTICE, min_length=1)

    @model_validator(mode="after")
    def _reserves_fit(self) -> BudgetConfig:
        if self.max_output_tokens + self.json_overhead_tokens >= self.context_window:
            raise ValueError("output + JSON reserves alone consume the whole context window")
        return self


class BudgetRequest(BaseModel):
    system: str | list[TextBlock] = ""
    messages: list[Message]
    tools: list[dict[str, object]] = Field(default_factory=list)


class BudgetLedger(BaseModel):
    """Where every token of the window went. Sums are exact by construction."""

    context_window: int
    reserved_output: int
    reserved_json: int
    safety_margin: int
    system_tokens: int
    tools_tokens: int
    history_budget: int
    history_tokens_before: int
    history_tokens_after: int

    @property
    def headroom(self) -> int:
        return self.history_budget - self.history_tokens_after


class BudgetResult(BaseModel):
    system: str | list[TextBlock]
    messages: list[Message]
    tools: list[dict[str, object]]
    dropped_messages: int
    dropped_units: int
    elision_inserted: bool
    truncated: bool
    ledger: BudgetLedger
    elapsed_ms: float


@dataclass(frozen=True, slots=True)
class _Unit:
    """Atomic slice ``messages[start:end]`` with its cached token cost (internal, hot path)."""

    start: int
    end: int
    tokens: int
    starts_with_user: bool


def _tool_ids(message: Message) -> tuple[list[str], list[str]]:
    """(tool_use ids, tool_result ids) without materializing blocks for str content."""
    content = message.content
    if isinstance(content, str):
        return [], []
    uses = [b.id for b in content if isinstance(b, ToolUseBlock)]
    results = [b.tool_use_id for b in content if isinstance(b, ToolResultBlock)]
    return uses, results


# --------------------------------------------------------------------- manager
class TokenBudgetManager:
    """Prune conversation history to fit a strict token budget."""

    def __init__(self, tokenizer: Tokenizer, config: BudgetConfig | None = None,
                 clock: Callable[[], float] = time.perf_counter) -> None:
        self.config = config or BudgetConfig()
        self._tokenizer = tokenizer
        self._clock = clock
        mult = self.config.estimate_multiplier
        raw_count = tokenizer.count

        # Cache by string value. Python caches str hashes on the object, so a
        # repeated lookup of the same history string is O(1) after the first call.
        @lru_cache(maxsize=65_536)
        def _count(text: str) -> int:
            return math.ceil(raw_count(text) * mult) if text else 0

        self._count = _count

    # -- public API
    def fit(self, request: BudgetRequest) -> BudgetResult:
        t0 = self._clock()
        cfg = self.config
        messages = request.messages
        self._validate(messages)

        system_tokens = self._system_tokens(request.system)
        tools_tokens = self._count(canonical_json(request.tools)) if request.tools else 0
        margin = math.ceil(cfg.context_window * cfg.safety_margin_ratio)
        fixed = system_tokens + tools_tokens + cfg.max_output_tokens + cfg.json_overhead_tokens + margin
        if fixed > cfg.context_window:
            raise SystemPromptOverflowError(fixed, cfg.context_window)
        budget = cfg.context_window - fixed

        costs = [self._message_tokens(m) for m in messages]
        units = self._build_units(messages, costs)
        total_before = sum(costs)
        notice_cost = cfg.per_message_overhead + self._count(cfg.elision_notice)

        pinned: _Unit | None = None
        if cfg.pin_first_user_turn and len(units) > 1 and units[0].starts_with_user:
            pinned = units[0]
        floor = 1 if pinned else 0  # index of the oldest unit eligible for the suffix

        # Walk newest -> oldest, admitting whole units while they fit.
        used = pinned.tokens if pinned else 0
        first_kept = len(units)
        for i in range(len(units) - 1, floor - 1, -1):
            if used + units[i].tokens > budget:
                break
            used += units[i].tokens
            first_kept = i

        truncated = False
        final_messages: list[Message] = list(messages)
        last = units[-1]
        if first_kept == len(units):
            # Even the mandatory newest unit did not fit.
            need_notice = not last.starts_with_user and pinned is None and len(units) > 1
            required = used + last.tokens + (notice_cost if need_notice else 0)
            if cfg.oversized_turn_policy == "error":
                raise OversizedTurnError(required, budget)
            allowed = budget - (required - last.tokens)
            final_messages, new_cost = self._truncate_unit(messages, last, allowed)
            truncated = True
            last = replace(last, tokens=new_cost)
            units[-1] = last
            used += new_cost
            first_kept = len(units) - 1

        # Boundary repair. A suffix that opens with an assistant message is either
        # an answer whose question was dropped, or a tool_use/tool_result pair.
        # Preferred fix: advance to the next human (user-text) turn -- this only
        # frees tokens. Fallback when no such turn remains (an agent loop in
        # progress): insert a short user elision notice so the request still
        # starts with ``user``.
        need_notice = False
        if first_kept > floor and not units[first_kept].starts_with_user:
            nxt = next((j for j in range(first_kept + 1, len(units)) if units[j].starts_with_user), None)
            if nxt is not None:
                used -= sum(u.tokens for u in units[first_kept:nxt])
                first_kept = nxt
            elif pinned is None:
                need_notice = True
                while used + notice_cost > budget and first_kept < len(units) - 1:
                    used -= units[first_kept].tokens
                    first_kept += 1
                if used + notice_cost > budget:
                    raise OversizedTurnError(used + notice_cost, budget)
                used += notice_cost

        kept: list[Message] = []
        if pinned is not None:
            kept.extend(final_messages[pinned.start:pinned.end])
        if need_notice:
            kept.append(Message(role="user", content=cfg.elision_notice))
        kept.extend(final_messages[units[first_kept].start:])

        dropped_units = first_kept - floor
        dropped_messages = units[first_kept].start - (pinned.end if pinned else 0)
        ledger = BudgetLedger(
            context_window=cfg.context_window,
            reserved_output=cfg.max_output_tokens,
            reserved_json=cfg.json_overhead_tokens,
            safety_margin=margin,
            system_tokens=system_tokens,
            tools_tokens=tools_tokens,
            history_budget=budget,
            history_tokens_before=total_before,
            history_tokens_after=used,
        )
        elapsed_ms = (self._clock() - t0) * 1000.0
        if dropped_units or truncated:
            logger.info("budget: dropped %d units (%d msgs), truncated=%s, history %d->%d of %d",
                        dropped_units, dropped_messages, truncated, total_before, used, budget)
        return BudgetResult(
            system=request.system,  # the identical object: zero-loss by construction
            messages=kept,
            tools=request.tools,
            dropped_messages=dropped_messages,
            dropped_units=dropped_units,
            elision_inserted=need_notice,
            truncated=truncated,
            ledger=ledger,
            elapsed_ms=elapsed_ms,
        )

    # -- counting
    def _system_tokens(self, system: str | list[TextBlock]) -> int:
        if isinstance(system, str):
            return self._count(system)
        return sum(self._count(b.text) for b in system)

    def _message_tokens(self, message: Message) -> int:
        count = self._count
        content = message.content
        if isinstance(content, str):
            return self.config.per_message_overhead + count(content)
        total = self.config.per_message_overhead
        for block in content:
            if isinstance(block, TextBlock):
                total += count(block.text)
            elif isinstance(block, ToolUseBlock):
                total += count(block.name) + count(canonical_json(block.input))
            elif isinstance(block, ToolResultBlock):
                if isinstance(block.content, str):
                    total += count(block.content)
                else:
                    total += sum(count(b.text) for b in block.content)
        return total

    # -- structure
    @staticmethod
    def _validate(messages: Sequence[Message]) -> None:
        if not messages:
            raise InvalidConversationError("messages must not be empty")
        if messages[0].role != "user":
            raise InvalidConversationError("the first message must have role 'user'")
        if messages[-1].role != "user":
            raise InvalidConversationError("the last message must have role 'user'")
        pending: list[str] = []
        for idx, msg in enumerate(messages):
            uses, results = _tool_ids(msg)
            if pending:
                if msg.role != "user" or sorted(results) != sorted(pending):
                    raise InvalidConversationError(
                        f"message {idx} must carry tool_result for every tool_use {pending}"
                    )
            elif results:
                raise InvalidConversationError(f"message {idx} has orphan tool_result {results}")
            if msg.role == "user" and uses:
                raise InvalidConversationError(f"message {idx}: users cannot emit tool_use")
            pending = uses

    @staticmethod
    def _build_units(messages: Sequence[Message], costs: Sequence[int]) -> list[_Unit]:
        units: list[_Unit] = []
        i = 0
        n = len(messages)
        while i < n:
            msg = messages[i]
            end = i + 2 if (msg.role == "assistant" and _tool_ids(msg)[0]) else i + 1
            units.append(_Unit(start=i, end=end, tokens=sum(costs[i:end]),
                               starts_with_user=msg.role == "user"))
            i = end
        return units

    # -- oversized handling
    def _truncate_unit(self, messages: Sequence[Message], unit: _Unit,
                       allowed: int) -> tuple[list[Message], int]:
        """Shrink the largest text payloads of the newest unit, keeping head and tail."""
        overflow = unit.tokens - allowed
        if allowed <= 0:
            raise OversizedTurnError(unit.tokens, max(allowed, 0))
        new_messages = list(messages)
        for idx in range(unit.start, unit.end):
            if overflow <= 0:
                break
            msg = new_messages[idx]
            blocks = msg.blocks()
            order = sorted(range(len(blocks)), key=lambda b: -self._block_text_tokens(blocks[b]))
            for b in order:
                if overflow <= 0:
                    break
                block = blocks[b]
                text = self._block_text(block)
                if text is None:
                    continue
                have = self._count(text)
                new_text = self._shrink_to(text, max(have - overflow, 0))
                overflow -= have - self._count(new_text)
                blocks[b] = self._with_text(block, new_text)
            # Preserve the caller's shape: shorthand string content stays a string.
            if isinstance(msg.content, str) and isinstance(blocks[0], TextBlock):
                new_messages[idx] = Message(role=msg.role, content=blocks[0].text)
            else:
                new_messages[idx] = Message(role=msg.role, content=blocks)
        new_cost = sum(self._message_tokens(m) for m in new_messages[unit.start:unit.end])
        if new_cost > allowed:
            raise OversizedTurnError(new_cost, allowed)
        return new_messages, new_cost

    def _shrink_to(self, text: str, target: int) -> str:
        """Return a head+marker+tail version of ``text`` costing <= ``target`` tokens.

        Re-tokenizing at the splice can merge differently than the original
        (a token boundary moves by one or two), so we measure and tighten.
        """
        keep = max(target - self._count(_TRUNCATION_MARKER.format(n=self._count(text))), 0)
        candidate = self._shrink(text, keep)
        for _ in range(8):
            cost = self._count(candidate)
            if cost <= target or keep == 0:
                break
            keep = max(keep - (cost - target), 0)
            candidate = self._shrink(text, keep)
        return candidate

    def _shrink(self, text: str, keep_tokens: int) -> str:
        ids = self._tokenizer.encode(text)
        head = keep_tokens // 2
        tail = keep_tokens - head
        removed = len(ids) - keep_tokens
        tail_ids = ids[len(ids) - tail:] if tail else []
        return (self._tokenizer.decode(ids[:head]) + _TRUNCATION_MARKER.format(n=removed)
                + self._tokenizer.decode(tail_ids))

    @staticmethod
    def _block_text(block: TextBlock | ToolUseBlock | ToolResultBlock) -> str | None:
        if isinstance(block, TextBlock):
            return block.text
        if isinstance(block, ToolResultBlock) and isinstance(block.content, str):
            return block.content
        return None

    def _block_text_tokens(self, block: TextBlock | ToolUseBlock | ToolResultBlock) -> int:
        text = self._block_text(block)
        return self._count(text) if text else 0

    @staticmethod
    def _with_text(block: TextBlock | ToolUseBlock | ToolResultBlock,
                   text: str) -> TextBlock | ToolUseBlock | ToolResultBlock:
        if isinstance(block, TextBlock):
            return TextBlock(text=text)
        if isinstance(block, ToolResultBlock):
            return block.model_copy(update={"content": text})
        return block
