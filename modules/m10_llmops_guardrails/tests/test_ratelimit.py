from __future__ import annotations

import math
import threading
from datetime import UTC, datetime

import pytest

from m10_llmops_guardrails.errors import BudgetExceeded, RateLimitExceeded
from m10_llmops_guardrails.ratelimit import BudgetLedger, RateLimitPolicy, TenantRateLimiter, TokenBucket


class Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


def test_bucket_burst_then_refill() -> None:
    clock = Clock()
    bucket = TokenBucket(capacity=2, refill_per_s=1, clock=clock)
    assert bucket.try_acquire() == (True, 0.0)
    assert bucket.try_acquire() == (True, 0.0)
    allowed, retry = bucket.try_acquire()
    assert not allowed and retry == pytest.approx(1.0)
    clock.t += 0.5
    allowed, retry = bucket.try_acquire()
    assert not allowed and retry == pytest.approx(0.5)
    clock.t += 0.5
    assert bucket.try_acquire()[0]


def test_bucket_never_exceeds_capacity() -> None:
    clock = Clock()
    bucket = TokenBucket(capacity=3, refill_per_s=10, clock=clock)
    clock.t += 1000
    assert bucket.available == 3


def test_bucket_cost_above_capacity_is_never_allowed() -> None:
    allowed, retry = TokenBucket(1, 1, clock=Clock()).try_acquire(cost=2)
    assert not allowed and math.isinf(retry)


def test_bucket_rejects_bad_config() -> None:
    with pytest.raises(ValueError):
        TokenBucket(0, 1)


def test_tenant_isolation() -> None:
    limiter = TenantRateLimiter(clock=Clock())
    policy = RateLimitPolicy(requests_per_second=1, burst=1)
    limiter.check("a", policy)
    limiter.check("b", policy)  # independent bucket
    with pytest.raises(RateLimitExceeded) as info:
        limiter.check("a", policy)
    assert info.value.retry_after_s == pytest.approx(1.0)


def test_bucket_thread_safety() -> None:
    bucket = TokenBucket(capacity=100, refill_per_s=0.0001, clock=Clock())
    granted = []

    def worker() -> None:
        for _ in range(50):
            granted.append(bucket.try_acquire()[0])

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sum(granted) == 100


def test_budget_reserve_commit_release() -> None:
    ledger = BudgetLedger(now=lambda: datetime(2026, 10, 5, tzinfo=UTC))
    res = ledger.reserve("t", 600, monthly_limit=1000)
    assert ledger.remaining("t", 1000) == 400
    with pytest.raises(BudgetExceeded) as info:
        ledger.reserve("t", 500, monthly_limit=1000)
    assert info.value.remaining == 400
    ledger.commit(res, 250)
    assert ledger.used("t") == 250
    assert ledger.remaining("t", 1000) == 750
    res2 = ledger.reserve("t", 700, monthly_limit=1000)
    ledger.release(res2)
    assert ledger.remaining("t", 1000) == 750


def test_budget_double_commit_is_ignored() -> None:
    ledger = BudgetLedger()
    res = ledger.reserve("t", 10, monthly_limit=100)
    ledger.commit(res, 10)
    ledger.commit(res, 10)
    assert ledger.used("t") == 10


def test_budget_resets_each_month() -> None:
    now = {"v": datetime(2026, 10, 31, 23, 59, tzinfo=UTC)}
    ledger = BudgetLedger(now=lambda: now["v"])
    ledger.commit(ledger.reserve("t", 100, monthly_limit=100), 100)
    with pytest.raises(BudgetExceeded):
        ledger.reserve("t", 1, monthly_limit=100)
    now["v"] = datetime(2026, 11, 1, 0, 0, tzinfo=UTC)
    assert ledger.remaining("t", 100) == 100
