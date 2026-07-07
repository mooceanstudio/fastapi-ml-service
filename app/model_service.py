"""Model loading and inference orchestration.

The :class:`ModelService` owns the deserialized scikit-learn pipeline and its
associated metadata. It is created empty and loaded explicitly at application
startup so that a missing or corrupt artifact degrades gracefully: the service
still starts, ``/health`` reports ``model_loaded == false``, and scoring
endpoints return ``503`` instead of crashing the process.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from app.features import CLASS_LABELS, FEATURE_SCHEMA

logger = logging.getLogger(__name__)

# Probability thresholds that bucket a churn score into a coarse risk band.
RISK_BANDS: tuple[tuple[float, str], ...] = (
    (0.34, "low"),
    (0.67, "medium"),
    (1.01, "high"),
)


class ModelNotLoadedError(RuntimeError):
    """Raised when a scoring operation is attempted with no model in memory."""


def risk_band_for(probability: float) -> str:
    """Map a churn probability onto a coarse ``low``/``medium``/``high`` band."""
    for upper, label in RISK_BANDS:
        if probability < upper:
            return label
    return "high"


class ModelService:
    """Holds a trained pipeline and performs inference against it."""

    def __init__(self) -> None:
        self._pipeline: Any | None = None
        self._metadata: dict[str, Any] = {}

    @property
    def is_loaded(self) -> bool:
        """Whether a usable model is currently held in memory."""
        return self._pipeline is not None

    @property
    def metadata(self) -> dict[str, Any]:
        """Return the loaded model's metadata (empty dict if none loaded)."""
        return self._metadata

    def load(self, path: Path) -> bool:
        """Load a serialized model bundle from ``path``.

        Returns ``True`` on success. On any failure (missing file, unreadable
        artifact, malformed bundle) it logs the problem, leaves the service in
        the unloaded state, and returns ``False`` rather than raising, so that
        startup can continue.
        """
        if not path.exists():
            logger.warning(
                "Model artifact not found at %s; service starting without a "
                "model. Run 'python -m scripts.train' to create one.",
                path,
            )
            self._pipeline = None
            self._metadata = {}
            return False

        try:
            bundle = joblib.load(path)
            pipeline = bundle["pipeline"]
            metadata = bundle["metadata"]
        except Exception:  # noqa: BLE001 - startup must never crash on load
            logger.exception("Failed to load model artifact at %s", path)
            self._pipeline = None
            self._metadata = {}
            return False

        self._pipeline = pipeline
        self._metadata = metadata
        logger.info(
            "Loaded model '%s' v%s (%s) trained at %s",
            metadata.get("model_name"),
            metadata.get("model_version"),
            metadata.get("algorithm"),
            metadata.get("trained_at"),
        )
        return True

    def _require_model(self) -> Any:
        if self._pipeline is None:
            raise ModelNotLoadedError("No model is loaded.")
        return self._pipeline

    def predict_one(self, features: dict[str, Any]) -> dict[str, Any]:
        """Score a single feature dict and return the enriched result."""
        return self.predict_many([features])[0]

    def predict_many(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Score a list of feature dicts in a single vectorized call.

        A DataFrame with explicit, canonically ordered columns is passed to the
        pipeline so that column ordering in the request can never change the
        result.
        """
        pipeline = self._require_model()
        frame = pd.DataFrame(rows, columns=FEATURE_SCHEMA.all_names)

        probabilities = pipeline.predict_proba(frame)[:, 1]
        results: list[dict[str, Any]] = []
        for prob in probabilities:
            churn_prob = float(prob)
            predicted = int(churn_prob >= 0.5)
            results.append(
                {
                    "prediction": predicted,
                    "label": CLASS_LABELS[predicted],
                    "churn_probability": round(churn_prob, 4),
                    "risk_band": risk_band_for(churn_prob),
                }
            )
        return results
