"""Short-lived, in-memory sessions so follow-up questions don't require re-uploading.

Letters are personal, so nothing is persisted: sessions expire after a TTL and the
store is bounded (oldest evicted first).
"""

from __future__ import annotations

import secrets
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field

from anthropic.types import MessageParam

from .documents import Document
from .models import LetterAnalysis


@dataclass
class Session:
    document: Document
    analysis: LetterAnalysis
    history: list[MessageParam] = field(default_factory=list)
    last_used: float = 0.0


class SessionStore:
    def __init__(
        self,
        ttl_seconds: float = 30 * 60,
        max_sessions: int = 200,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._ttl = ttl_seconds
        self._max = max_sessions
        self._clock = clock
        self._items: OrderedDict[str, Session] = OrderedDict()

    def _evict_expired(self) -> None:
        cutoff = self._clock() - self._ttl
        for sid in [k for k, s in self._items.items() if s.last_used < cutoff]:
            del self._items[sid]

    def create(self, document: Document, analysis: LetterAnalysis) -> str:
        self._evict_expired()
        while len(self._items) >= self._max:
            self._items.popitem(last=False)
        sid = secrets.token_urlsafe(16)
        self._items[sid] = Session(document, analysis, last_used=self._clock())
        return sid

    def get(self, sid: str) -> Session | None:
        self._evict_expired()
        session = self._items.get(sid)
        if session:
            session.last_used = self._clock()
            self._items.move_to_end(sid)
        return session

    def __len__(self) -> int:
        return len(self._items)
