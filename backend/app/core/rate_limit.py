"""Thread-safe configurable sliding-window rate limiter behind a pluggable protocol."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class RateLimitDecision:
    """Outcome of a single rate-limit check."""

    allowed: bool
    remaining: int
    retry_after_seconds: int


@runtime_checkable
class RateLimiterProtocol(Protocol):
    """Abstract limiter interface (Redis-backed implementation can drop in later)."""

    def check(self, key: str) -> RateLimitDecision: ...


class InMemoryRateLimiter:
    """Single-process sliding-window rate limiter for Stage 4 development/testing."""

    def __init__(self, *, max_requests: int = 60, window_seconds: int = 60) -> None:
        self._max_requests = max_requests
        self._window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str) -> RateLimitDecision:
        now = time.monotonic()
        cutoff = now - self._window_seconds

        with self._lock:
            bucket = self._hits.setdefault(key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self._max_requests:
                oldest = bucket[0]
                retry_after = max(1, int(self._window_seconds - (now - oldest)) + 1)
                return RateLimitDecision(
                    allowed=False,
                    remaining=0,
                    retry_after_seconds=retry_after,
                )

            bucket.append(now)
            return RateLimitDecision(
                allowed=True,
                remaining=max(0, self._max_requests - len(bucket)),
                retry_after_seconds=0,
            )

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()
