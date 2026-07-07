"""Canonical feature specification for the churn model.

This module is the single source of truth for the model's input contract. It is
imported by both the training script (``scripts/train.py``) and the serving
layer (``app/schemas.py``) so that the two can never drift apart: if a category
is added here, both the synthetic data generator and the request validator pick
it up automatically.

Keeping the schema in plain Python (rather than only inside the serialized
pipeline) means the API can describe and validate requests even before a model
artifact has been loaded.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class NumericFeature:
    """A continuous or discrete numeric input feature."""

    name: str
    description: str
    minimum: float
    maximum: float
    unit: str = ""
    is_integer: bool = False


@dataclass(frozen=True)
class CategoricalFeature:
    """A categorical input feature with a closed set of allowed values."""

    name: str
    description: str
    categories: tuple[str, ...]


@dataclass(frozen=True)
class BooleanFeature:
    """A boolean flag input feature."""

    name: str
    description: str


# --- Numeric features -------------------------------------------------------
NUMERIC_FEATURES: tuple[NumericFeature, ...] = (
    NumericFeature(
        name="tenure_months",
        description="Number of months the customer has been with the company.",
        minimum=0,
        maximum=120,
        unit="months",
        is_integer=True,
    ),
    NumericFeature(
        name="monthly_charges",
        description="Amount billed to the customer each month.",
        minimum=0.0,
        maximum=500.0,
        unit="USD",
    ),
    NumericFeature(
        name="total_charges",
        description="Lifetime amount billed to the customer.",
        minimum=0.0,
        maximum=60000.0,
        unit="USD",
    ),
    NumericFeature(
        name="support_tickets",
        description="Support tickets opened by the customer in the last year.",
        minimum=0,
        maximum=50,
        unit="tickets",
        is_integer=True,
    ),
)

# --- Categorical features ---------------------------------------------------
CATEGORICAL_FEATURES: tuple[CategoricalFeature, ...] = (
    CategoricalFeature(
        name="contract_type",
        description="Billing contract length.",
        categories=("month-to-month", "one-year", "two-year"),
    ),
    CategoricalFeature(
        name="payment_method",
        description="Method the customer uses to pay their bill.",
        categories=(
            "electronic-check",
            "mailed-check",
            "bank-transfer",
            "credit-card",
        ),
    ),
    CategoricalFeature(
        name="internet_service",
        description="Type of internet service subscribed to.",
        categories=("dsl", "fiber-optic", "none"),
    ),
)

# --- Boolean features -------------------------------------------------------
BOOLEAN_FEATURES: tuple[BooleanFeature, ...] = (
    BooleanFeature(
        name="paperless_billing",
        description="Whether the customer is enrolled in paperless billing.",
    ),
    BooleanFeature(
        name="has_dependents",
        description="Whether the customer has dependents on their plan.",
    ),
)

# Human-readable labels for the two prediction classes.
TARGET_NAME = "churned"
CLASS_LABELS: dict[int, str] = {0: "retained", 1: "churned"}


@dataclass(frozen=True)
class FeatureSchema:
    """Aggregate view over every feature group used by the model."""

    numeric: tuple[NumericFeature, ...] = field(default=NUMERIC_FEATURES)
    categorical: tuple[CategoricalFeature, ...] = field(default=CATEGORICAL_FEATURES)
    boolean: tuple[BooleanFeature, ...] = field(default=BOOLEAN_FEATURES)

    @property
    def numeric_names(self) -> list[str]:
        return [f.name for f in self.numeric]

    @property
    def categorical_names(self) -> list[str]:
        return [f.name for f in self.categorical]

    @property
    def boolean_names(self) -> list[str]:
        return [f.name for f in self.boolean]

    @property
    def all_names(self) -> list[str]:
        """Ordered list of every feature column the model expects."""
        return self.numeric_names + self.categorical_names + self.boolean_names


FEATURE_SCHEMA = FeatureSchema()
