"""Lightweight, thread-safe, in-process metrics collection.

This intentionally avoids a heavyweight metrics backend (Prometheus client,
statsd, ...) so the service stays dependency-light and self-contained. It tracks
request counts, prediction outcomes, error counts, and a bounded ring buffer of
request latencies from which it derives mean and percentile figures on demand.

For a multi-replica production deployment these counters would be exported to a
central system; the :meth:`MetricsRegistry.snapshot` output maps cleanly onto a
Prometheus scrape or a StatsD push.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from statistics import mean


class MetricsRegistry:
    """Aggregates operational counters and latency samples.

    All public methods are safe to call from multiple worker threads.
    """

    def __init__(self, latency_window: int = 1_000) -> None:
        self._lock = threading.Lock()
        self._start_time = time.monotonic()
        self._total_requests = 0
        self._total_predictions = 0
        self._prediction_errors = 0
        self._class_counts: dict[int, int] = {0: 0, 1: 0}
        self._latencies_ms: deque[float] = deque(maxlen=latency_window)

    def record_request(self) -> None:
        """Count an inbound request that reached a scoring endpoint."""
        with self._lock:
            self._total_requests += 1

    def record_prediction(self, predicted_class: int, latency_ms: float) -> None:
        """Record a successful prediction and its latency."""
        with self._lock:
            self._total_predictions += 1
            self._class_counts[predicted_class] = (
                self._class_counts.get(predicted_class, 0) + 1
            )
            self._latencies_ms.append(latency_ms)

    def record_batch(self, predicted_classes: list[int], latency_ms: float) -> None:
        """Record a batch of predictions sharing one wall-clock latency."""
        if not predicted_classes:
            return
        per_record = latency_ms / len(predicted_classes)
        with self._lock:
            for cls in predicted_classes:
                self._total_predictions += 1
                self._class_counts[cls] = self._class_counts.get(cls, 0) + 1
                self._latencies_ms.append(per_record)

    def record_error(self) -> None:
        """Count a request that failed during scoring."""
        with self._lock:
            self._prediction_errors += 1

    @staticmethod
    def _percentile(samples: list[float], pct: float) -> float:
        """Return the ``pct`` percentile using nearest-rank on sorted samples."""
        if not samples:
            return 0.0
        ordered = sorted(samples)
        rank = max(0, min(len(ordered) - 1, round(pct / 100 * (len(ordered) - 1))))
        return ordered[rank]

    def snapshot(self) -> dict[str, object]:
        """Return a consistent point-in-time view of all metrics."""
        with self._lock:
            samples = list(self._latencies_ms)
            uptime = time.monotonic() - self._start_time
            latency = {
                "count": len(samples),
                "mean": round(mean(samples), 3) if samples else 0.0,
                "p50": round(self._percentile(samples, 50), 3),
                "p95": round(self._percentile(samples, 95), 3),
                "p99": round(self._percentile(samples, 99), 3),
                "max": round(max(samples), 3) if samples else 0.0,
            }
            return {
                "uptime_seconds": round(uptime, 3),
                "total_requests": self._total_requests,
                "total_predictions": self._total_predictions,
                "prediction_errors": self._prediction_errors,
                "predicted_retained": self._class_counts.get(0, 0),
                "predicted_churned": self._class_counts.get(1, 0),
                "latency_ms": latency,
            }

    def uptime_seconds(self) -> float:
        """Return seconds elapsed since the registry was created."""
        return time.monotonic() - self._start_time
