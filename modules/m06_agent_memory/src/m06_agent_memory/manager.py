"""MemoryManager: the conversation-memory facade an agent loop talks to.

It owns the token accounting, appends turns to SQLite, schedules background
compaction, and assembles the context window for the next model call -
including an emergency trim so a request can never exceed the budget even
while a compaction is still running.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any

from .condenser import CompactionPolicy, MemoryCondenser, context_tokens
from .llm import Summarizer
from .models import ChatMessage, ContextWindow, Role
from .store import SQLiteMemoryStore
from .tokens import HeuristicTokenCounter, TokenCounter, message_tokens

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class AppendResult:
    message: ChatMessage
    context_tokens: int
    compaction_scheduled: bool


class MemoryManager:
    """Thread-safe, SQLite-backed short-term memory with async compaction."""

    def __init__(
        self,
        store: SQLiteMemoryStore,
        summarizer: Summarizer,
        *,
        counter: TokenCounter | None = None,
        policy: CompactionPolicy | None = None,
    ) -> None:
        self.store = store
        self.counter: TokenCounter = counter or HeuristicTokenCounter()
        self.policy = policy or CompactionPolicy()
        self.condenser = MemoryCondenser(store, summarizer, self.counter, self.policy)

    async def append(self, session_id: str, user_id: str, role: Role, content: str) -> AppendResult:
        if not content.strip():
            raise ValueError("refusing to store an empty message")
        tokens = message_tokens(self.counter, content)
        message = await asyncio.to_thread(self.store.append_message, session_id, user_id, role, content, tokens)
        return await self.after_write(session_id, message)

    async def after_write(self, session_id: str, message: ChatMessage) -> AppendResult:
        used = await self.context_tokens(session_id)
        task = self.condenser.maybe_schedule(session_id, used)
        return AppendResult(message=message, context_tokens=used, compaction_scheduled=task is not None)

    async def context_tokens(self, session_id: str) -> int:
        summary, messages = await asyncio.to_thread(self.store.context_snapshot, session_id)
        return context_tokens(summary, messages)

    async def build_context(self, session_id: str) -> ContextWindow:
        """Summary + live buffer, trimmed (in the view only) to the hard budget."""
        summary, messages = await asyncio.to_thread(self.store.context_snapshot, session_id)
        budget = self.policy.context_budget_tokens
        total = context_tokens(summary, messages)
        trimmed = 0
        view = list(messages)
        while total > budget and len(view) > 1:
            dropped = view.pop(0)
            total -= dropped.tokens
            trimmed += 1
        if trimmed:
            logger.warning(
                "emergency trim on %s: dropped %d messages from the view (compaction lagging)",
                session_id, trimmed,
            )
        return ContextWindow(
            summary=summary.content if summary else None,
            messages=view,
            tokens=total,
            budget=budget,
            emergency_trimmed=trimmed,
        )

    async def aclose(self) -> None:
        await self.condenser.drain()


def to_anthropic_messages(window: ContextWindow, base_system: str) -> tuple[str, list[dict[str, Any]]]:
    """Render a ContextWindow as (system, messages) for ``client.messages.create``.

    * The rolling summary goes into the system prompt, not a fake user turn.
    * Claude requires the list to start with a ``user`` turn and roles to
      alternate; consecutive same-role turns are merged and a leading
      assistant turn (left behind by compaction) is folded into the summary.
    * The last message must not be an assistant turn - prefill is rejected
      on ``claude-opus-5-5`` - so a trailing assistant turn is moved to the
      system prompt as context.
    """
    system_parts = [base_system]
    if window.summary:
        system_parts.append(f"<conversation_summary>\n{window.summary}\n</conversation_summary>")
    rendered: list[dict[str, Any]] = []
    carried: list[str] = []
    for msg in window.messages:
        if msg.role == "system":
            system_parts.append(msg.content)
            continue
        role = "user" if msg.role in ("user", "tool") else "assistant"
        if not rendered and role == "assistant":
            carried.append(msg.content)
            continue
        if rendered and rendered[-1]["role"] == role:
            rendered[-1]["content"] += "\n\n" + msg.content
        else:
            rendered.append({"role": role, "content": msg.content})
    if rendered and rendered[-1]["role"] == "assistant":
        carried.append(rendered.pop()["content"])
    if carried:
        system_parts.append("<recent_assistant_context>\n" + "\n".join(carried) + "\n</recent_assistant_context>")
    if not rendered:
        raise ValueError("context has no user turn to send")
    return "\n\n".join(system_parts), rendered
