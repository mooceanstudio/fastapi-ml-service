"""Generate synthetic data, train a churn pipeline, evaluate, and serialize it.

Run directly to produce ``models/churn_model.joblib``::

    python -m scripts.train --samples 20000 --seed 42

The public functions (``generate_synthetic_dataset``, ``build_pipeline``,
``train_model``, ``serialize_model``) are deliberately importable so the test
suite can train a tiny model in a fixture without shelling out.

The synthetic generator encodes a plausible churn process (short-tenure,
month-to-month, electronic-check, high-charge customers churn more) so the model
learns genuine, explainable signal rather than noise.
"""

from __future__ import annotations

import argparse
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.features import CLASS_LABELS, FEATURE_SCHEMA

logger = logging.getLogger(__name__)

MODEL_NAME = "customer-churn-classifier"
MODEL_VERSION = "1.0.0"
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "churn_model.joblib"

# Weights of the latent linear churn model used to generate labels. Sign and
# magnitude reflect widely observed telecom churn drivers.
_CONTRACT_EFFECT = {"month-to-month": 1.15, "one-year": -0.35, "two-year": -1.10}
_PAYMENT_EFFECT = {
    "electronic-check": 0.75,
    "mailed-check": 0.10,
    "bank-transfer": -0.35,
    "credit-card": -0.40,
}
_INTERNET_EFFECT = {"fiber-optic": 0.55, "dsl": -0.05, "none": -0.65}


def generate_synthetic_dataset(
    n_samples: int = 20_000, seed: int = 42
) -> tuple[pd.DataFrame, pd.Series]:
    """Create a realistic synthetic churn dataset.

    Returns a ``(features, target)`` pair where ``features`` columns match
    :data:`app.features.FEATURE_SCHEMA` exactly and ``target`` is a 0/1 churn
    label sampled from a latent logistic model plus noise.
    """
    rng = np.random.default_rng(seed)

    # Tenure drives most downstream economics; draw a right-skewed distribution.
    tenure = rng.integers(0, 73, size=n_samples)

    contract = rng.choice(
        ["month-to-month", "one-year", "two-year"],
        size=n_samples,
        p=[0.55, 0.24, 0.21],
    )
    payment = rng.choice(
        ["electronic-check", "mailed-check", "bank-transfer", "credit-card"],
        size=n_samples,
        p=[0.34, 0.22, 0.22, 0.22],
    )
    internet = rng.choice(
        ["dsl", "fiber-optic", "none"], size=n_samples, p=[0.34, 0.44, 0.22]
    )

    # Monthly charge depends on internet tier plus noise; total tracks tenure.
    base_charge = np.select(
        [internet == "fiber-optic", internet == "dsl", internet == "none"],
        [80.0, 55.0, 20.0],
    )
    monthly = np.clip(base_charge + rng.normal(0, 12, n_samples), 15.0, 500.0)
    total = np.clip(
        monthly * np.maximum(tenure, 1) * rng.uniform(0.85, 1.05, n_samples),
        0.0,
        60_000.0,
    )

    support = rng.poisson(1.6, size=n_samples).clip(0, 50)
    paperless = rng.random(n_samples) < 0.58
    dependents = rng.random(n_samples) < 0.30

    # Latent linear churn score -> probability via the logistic function.
    logit = (
        -0.4
        + np.vectorize(_CONTRACT_EFFECT.get)(contract)
        + np.vectorize(_PAYMENT_EFFECT.get)(payment)
        + np.vectorize(_INTERNET_EFFECT.get)(internet)
        - 0.045 * tenure
        + 0.011 * (monthly - 65.0)
        + 0.16 * support
        + 0.18 * paperless
        - 0.45 * dependents
        + rng.normal(0, 0.35, n_samples)
    )
    probability = 1.0 / (1.0 + np.exp(-logit))
    churned = (rng.random(n_samples) < probability).astype(int)

    features = pd.DataFrame(
        {
            "tenure_months": tenure.astype(int),
            "monthly_charges": monthly.round(2),
            "total_charges": total.round(2),
            "support_tickets": support.astype(int),
            "contract_type": contract,
            "payment_method": payment,
            "internet_service": internet,
            "paperless_billing": paperless,
            "has_dependents": dependents,
        }
    )[FEATURE_SCHEMA.all_names]
    target = pd.Series(churned, name="churned")
    return features, target


def build_pipeline(algorithm: str = "gradient_boosting", seed: int = 42) -> Pipeline:
    """Assemble a preprocessing + classifier pipeline.

    Numeric features are standardized, categoricals one-hot encoded, and boolean
    flags passed through untouched. The whole thing is a single serializable
    :class:`~sklearn.pipeline.Pipeline` so preprocessing can never skew between
    training and serving.
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), FEATURE_SCHEMA.numeric_names),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", drop="if_binary"),
                FEATURE_SCHEMA.categorical_names,
            ),
            ("boolean", "passthrough", FEATURE_SCHEMA.boolean_names),
        ],
        remainder="drop",
    )

    if algorithm == "random_forest":
        classifier: Any = RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=20,
            n_jobs=-1,
            random_state=seed,
        )
    elif algorithm == "gradient_boosting":
        classifier = GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.1,
            max_depth=3,
            random_state=seed,
        )
    else:  # pragma: no cover - guarded by argparse choices
        raise ValueError(f"Unknown algorithm: {algorithm!r}")

    return Pipeline(
        steps=[("preprocess", preprocessor), ("classifier", classifier)]
    )


def evaluate(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float]:
    """Compute held-out classification metrics for a fitted pipeline."""
    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]
    return {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "precision": round(float(precision_score(y_test, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, predictions, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, predictions, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
    }


def train_model(
    n_samples: int = 20_000,
    seed: int = 42,
    algorithm: str = "gradient_boosting",
    test_size: float = 0.2,
) -> tuple[Pipeline, dict[str, Any]]:
    """Generate data, fit a pipeline, evaluate it, and build its metadata."""
    features, target = generate_synthetic_dataset(n_samples=n_samples, seed=seed)
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=test_size,
        stratify=target,
        random_state=seed,
    )

    pipeline = build_pipeline(algorithm=algorithm, seed=seed)
    pipeline.fit(X_train, y_train)
    metrics = evaluate(pipeline, X_test, y_test)

    metadata: dict[str, Any] = {
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "algorithm": algorithm,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "training_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "sklearn_version": sklearn.__version__,
        "seed": seed,
        "class_labels": {str(k): v for k, v in CLASS_LABELS.items()},
        "class_balance": {
            "churned": round(float(target.mean()), 4),
            "retained": round(float(1 - target.mean()), 4),
        },
        "feature_order": FEATURE_SCHEMA.all_names,
        "metrics": metrics,
    }
    return pipeline, metadata


def serialize_model(pipeline: Pipeline, metadata: dict[str, Any], path: Path) -> None:
    """Persist the pipeline and its metadata as a single joblib bundle."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, "metadata": metadata}, path)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the churn model.")
    parser.add_argument(
        "--samples", type=int, default=20_000, help="Synthetic samples to generate."
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--algorithm",
        choices=["gradient_boosting", "random_forest"],
        default="gradient_boosting",
        help="Classifier family to train.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Destination path for the serialized model bundle.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point: train, report, and serialize the model."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args(argv)

    logger.info(
        "Training %s on %d synthetic samples (seed=%d)...",
        args.algorithm,
        args.samples,
        args.seed,
    )
    pipeline, metadata = train_model(
        n_samples=args.samples, seed=args.seed, algorithm=args.algorithm
    )
    serialize_model(pipeline, metadata, args.output)

    metrics = metadata["metrics"]
    logger.info("Evaluation on %d held-out samples:", metadata["test_samples"])
    for name, value in metrics.items():
        logger.info("  %-10s %.4f", name, value)
    logger.info("Saved model bundle -> %s", args.output)


if __name__ == "__main__":
    main()
