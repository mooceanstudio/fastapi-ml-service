"""Focused unit tests for the pieces of business logic that sit beneath the API.

The end-to-end suite in ``test_api.py`` exercises the HTTP surface; these tests
pin down the smaller, pure components directly so a regression in the risk-band
thresholds or the metrics arithmetic fails fast and in isolation.
"""

from __future__ import annotations

import pytest

from app.features import FEATURE_SCHEMA
from app.metrics import MetricsRegistry
from app.model_service import RISK_BANDS, risk_band_for


class TestRiskBands:
    @pytest.mark.parametrize(
        "probability, expected",
        [
            (0.0, "low"),
            (0.33, "low"),
            (0.34, "medium"),
            (0.5, "medium"),
            (0.66, "medium"),
            (0.67, "high"),
            (0.99, "high"),
            (1.0, "high"),
        ],
    )
    def test_band_boundaries(self, probability: float, expected: str) -> None:
        assert risk_band_for(probability) == expected

    def test_bands_are_monotonic_and_cover_unit_interval(self) -> None:
        # Upper edges strictly increase and the final band absorbs probability 1.
        uppers = [upper for upper, _ in RISK_BANDS]
        assert uppers == sorted(uppers)
        assert uppers[-1] > 1.0


class TestMetricsRegistry:
    def test_single_prediction_accounting(self) -> None:
        registry = MetricsRegistry()
        registry.record_request()
        registry.record_prediction(1, latency_ms=12.0)

        snap = registry.snapshot()
        assert snap["total_requests"] == 1
        assert snap["total_predictions"] == 1
        assert snap["predicted_churned"] == 1
        assert snap["predicted_retained"] == 0
        assert snap["latency_ms"]["count"] == 1
        assert snap["latency_ms"]["max"] == 12.0

    def test_batch_splits_latency_evenly(self) -> None:
        registry = MetricsRegistry()
        registry.record_batch([0, 1, 0, 1], latency_ms=40.0)

        snap = registry.snapshot()
        assert snap["total_predictions"] == 4
        assert snap["predicted_retained"] == 2
        assert snap["predicted_churned"] == 2
        # 40ms spread across 4 records -> 10ms each.
        assert snap["latency_ms"]["count"] == 4
        assert snap["latency_ms"]["max"] == 10.0

    def test_empty_batch_is_a_no_op(self) -> None:
        registry = MetricsRegistry()
        registry.record_batch([], latency_ms=5.0)
        assert registry.snapshot()["total_predictions"] == 0

    def test_error_counter(self) -> None:
        registry = MetricsRegistry()
        registry.record_error()
        registry.record_error()
        assert registry.snapshot()["prediction_errors"] == 2

    def test_latency_percentiles_are_ordered(self) -> None:
        registry = MetricsRegistry()
        for value in range(1, 101):  # 1..100 ms
            registry.record_prediction(0, latency_ms=float(value))

        latency = registry.snapshot()["latency_ms"]
        assert latency["count"] == 100
        assert latency["p50"] <= latency["p95"] <= latency["p99"] <= latency["max"]
        assert latency["max"] == 100.0

    def test_latency_window_is_bounded(self) -> None:
        registry = MetricsRegistry(latency_window=10)
        for value in range(50):
            registry.record_prediction(0, latency_ms=float(value))
        # Only the most recent 10 samples are retained for percentile math.
        assert registry.snapshot()["latency_ms"]["count"] == 10

    def test_empty_registry_reports_zeroed_latency(self) -> None:
        latency = MetricsRegistry().snapshot()["latency_ms"]
        assert latency["count"] == 0
        assert latency["mean"] == 0.0
        assert latency["max"] == 0.0


class TestFeatureSchema:
    def test_all_names_are_unique_and_ordered(self) -> None:
        names = FEATURE_SCHEMA.all_names
        assert len(names) == len(set(names))
        assert names == (
            FEATURE_SCHEMA.numeric_names
            + FEATURE_SCHEMA.categorical_names
            + FEATURE_SCHEMA.boolean_names
        )
