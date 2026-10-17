"""Per-tenant token-bucket rate limiting and monthly token budgets.

Both components take an injectable clock so tests are deterministic and fast (no
``sleep``). Both are in-memory and thread-safe for a single process. In a horizontally
scaled gateway the *state* moves to Redis (a Lua script doing refill+take atomically
for the bucket; ``INCRBY`` on a ``budget:{tenant}:{yyyy-mm}`` key with an expiry for
the ledger) while the interfaces below stay the same.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime

from pydantic import BaseModel, Field

from .errors import BudgetExceeded, RateLimitExceeded

logger = logging.getLogger(__name__)

Clock = Callable[[], float]
WallClock = Callable[[], datetime]


class TokenBucket:
    """Classic token bucket: ``capacity`` burst, refilled at ``refill_per_s``."""

    def __init__(self, capacity: float, refill_per_s: float, *, clock: Clock = time.monotonic) -> None:
        if capacity <= 0 or refill_per_s <= 0:
            raise ValueError("capacity and refill_per_s must be positive")
        self.capacity = float(capacity)
        self.refill_per_s = float(refill_per_s)
        self._clock = clock
        self._tokens = float(capacity)
        self._updated = clock()
        self._lock = threading.Lock()

    def _refill(self, now: float) -> None:
        elapsed = max(0.0, now - self._updated)
        self._tokens = min(self.capacity, self._tokens + elapsed * self.refill_per_s)
        self._updated = now

    def try_acquire(self, cost: float = 1.0) -> tuple[bool, float]:
        """Take ``cost`` tokens if available. Returns (allowed, retry_after_seconds)."""
        if cost > self.capacity:
            return False, float("inf")
        with self._lock:
            now = self._clock()
            self._refill(now)
            if self._tokens >= cost:
                self._tokens -= cost
                return True, 0.0
            return False, (cost - self._tokens) / self.refill_per_s

    @property
    def available(self) -> float:
        with self._lock:
            self._refill(self._clock())
            return self._tokens


class RateLimitPolicy(BaseModel):
    requests_per_second: float = Field(default=5.0, gt=0)
    burst: int = Field(default=10, ge=1)


class TenantRateLimiter:
    """One bucket per tenant, created lazily from that tenant's policy."""

    def __init__(self, *, clock: Clock = time.monotonic) -> None:
        self._clock = clock
        self._buckets: dict[str, TokenBucket] = {}
        self._lock = threading.Lock()

    def check(self, tenant_id: str, policy: RateLimitPolicy) -> None:
        with self._lock:
            bucket = self._buckets.get(tenant_id)
            if bucket is None:
                bucket = TokenBucket(policy.burst, policy.requests_per_second, clock=self._clock)
                self._buckets[tenant_id] = bucket
        allowed, retry_after = bucket.try_acquire()
        if not allowed:
            logger.info("rate limited tenant=%s retry_after=%.3f", tenant_id, retry_after)
            raise RateLimitExceeded(tenant_id, retry_after)


@dataclass(slots=True)
class Reservation:
    tenant_id: str
    period: str
    tokens: int
    reservation_id: str = field(default_factory=lambda: uuid.uuid4().hex)


class BudgetLedger:
    """Monthly token budgets with reserve -> commit/release semantics.

    Reserving the *worst-case* tokens before calling the model prevents N concurrent
    requests from each seeing "budget left" and collectively overshooting it.
    """

    def __init__(self, *, now: WallClock = lambda: datetime.now(UTC)) -> None:
        self._now = now
        self._used: dict[tuple[str, str], int] = {}
        self._reserved: dict[tuple[str, str], int] = {}
        self._open: dict[str, Reservation] = {}
        self._lock = threading.Lock()

    def period(self) -> str:
        return self._now().strftime("%Y-%m")

    def used(self, tenant_id: str) -> int:
        with self._lock:
            return self._used.get((tenant_id, self.period()), 0)

    def remaining(self, tenant_id: str, monthly_limit: int) -> int:
        key = (tenant_id, self.period())
        with self._lock:
            return max(0, monthly_limit - self._used.get(key, 0) - self._reserved.get(key, 0))

    def reserve(self, tenant_id: str, tokens: int, monthly_limit: int) -> Reservation:
        if tokens < 0:
            raise ValueError("tokens must be non-negative")
        period = self.period()
        key = (tenant_id, period)
        with self._lock:
            remaining = monthly_limit - self._used.get(key, 0) - self._reserved.get(key, 0)
            if tokens > remaining:
                raise BudgetExceeded(tenant_id, tokens, max(0, remaining))
            self._reserved[key] = self._reserved.get(key, 0) + tokens
            res = Reservation(tenant_id=tenant_id, period=period, tokens=tokens)
            self._open[res.reservation_id] = res
            return res

    def commit(self, reservation: Reservation, actual_tokens: int) -> None:
        """Replace the reservation with actual usage (may exceed it slightly; logged)."""
        key = (reservation.tenant_id, reservation.period)
        with self._lock:
            if self._open.pop(reservation.reservation_id, None) is None:
                logger.warning("commit of unknown/closed reservation %s", reservation.reservation_id)
                return
            self._reserved[key] = max(0, self._reserved.get(key, 0) - reservation.tokens)
            self._used[key] = self._used.get(key, 0) + max(0, actual_tokens)
        if actual_tokens > reservation.tokens:
            logger.warning(
                "tenant %s used %d tokens, above its reservation of %d",
                reservation.tenant_id,
                actual_tokens,
                reservation.tokens,
            )

    def release(self, reservation: Reservation) -> None:
        self.commit(reservation, 0)
