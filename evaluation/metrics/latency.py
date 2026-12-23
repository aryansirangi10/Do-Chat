"""Latency statistics (mean, median, P95, throughput) and memory measurement helpers."""

from __future__ import annotations

import math
import statistics
import time
import tracemalloc
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

T = TypeVar("T")


@dataclass(slots=True)
class LatencySummary:
    count: int
    mean_ms: float
    median_ms: float
    p95_ms: float
    min_ms: float
    max_ms: float
    throughput_ops_per_sec: float


def summarize_latencies(samples_ms: list[float]) -> LatencySummary:
    """Compute exact descriptive latency statistics using nearest-rank P95."""
    if not samples_ms:
        return LatencySummary(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    ordered = sorted(samples_ms)
    n = len(ordered)
    total_ms = sum(ordered)
    p95_idx = min(n - 1, max(0, math.ceil(0.95 * n) - 1))
    throughput = (n * 1000.0 / total_ms) if total_ms > 0.0 else 0.0
    return LatencySummary(
        count=n,
        mean_ms=round(statistics.fmean(ordered), 3),
        median_ms=round(statistics.median(ordered), 3),
        p95_ms=round(ordered[p95_idx], 3),
        min_ms=round(ordered[0], 3),
        max_ms=round(ordered[-1], 3),
        throughput_ops_per_sec=round(throughput, 2),
    )


def measure_call(fn: Callable[[], T]) -> tuple[T, float]:
    """Run *fn* and return ``(result, elapsed_ms)`` using monotonic high-res timer."""
    start = time.perf_counter()
    result = fn()
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return result, elapsed_ms


def measure_with_peak_memory(fn: Callable[[], T]) -> tuple[T, float, float]:
    """Run *fn* tracking elapsed ms and Python peak traced allocation (KiB)."""
    tracemalloc.start()
    try:
        result, elapsed_ms = measure_call(fn)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return result, elapsed_ms, round(peak_bytes / 1024.0, 2)
