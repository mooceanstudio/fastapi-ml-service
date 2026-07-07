"""Pydantic request and response models for the inference API.

The request model (:class:`CustomerFeatures`) mirrors the canonical feature
specification in :mod:`app.features`. Field constraints (ranges, enums) are
declared explicitly here so that FastAPI generates a precise OpenAPI schema and
returns descriptive ``422`` errors for malformed input — the model itself never
sees out-of-domain values.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.features import FEATURE_SCHEMA


class CustomerFeatures(BaseModel):
    """A single customer record to score for churn risk."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "tenure_months": 8,
                "monthly_charges": 89.4,
                "total_charges": 712.5,
                "support_tickets": 4,
                "contract_type": "month-to-month",
                "payment_method": "electronic-check",
                "internet_service": "fiber-optic",
                "paperless_billing": True,
                "has_dependents": False,
            }
        },
    )

    tenure_months: int = Field(
        ..., ge=0, le=120, description="Months the customer has been active."
    )
    monthly_charges: float = Field(
        ..., ge=0.0, le=500.0, description="Amount billed each month, in USD."
    )
    total_charges: float = Field(
        ..., ge=0.0, le=60_000.0, description="Lifetime amount billed, in USD."
    )
    support_tickets: int = Field(
        ..., ge=0, le=50, description="Support tickets opened in the last year."
    )
    contract_type: Literal["month-to-month", "one-year", "two-year"] = Field(
        ..., description="Billing contract length."
    )
    payment_method: Literal[
        "electronic-check", "mailed-check", "bank-transfer", "credit-card"
    ] = Field(..., description="Payment method used for billing.")
    internet_service: Literal["dsl", "fiber-optic", "none"] = Field(
        ..., description="Type of internet service subscribed to."
    )
    paperless_billing: bool = Field(
        ..., description="Whether the customer uses paperless billing."
    )
    has_dependents: bool = Field(
        ..., description="Whether the customer has dependents on the plan."
    )

    def to_ordered_row(self) -> dict[str, object]:
        """Return the features as a dict in canonical model-column order."""
        data = self.model_dump()
        return {name: data[name] for name in FEATURE_SCHEMA.all_names}


class BatchPredictRequest(BaseModel):
    """A batch of customer records to score in a single call."""

    model_config = ConfigDict(extra="forbid")

    records: list[CustomerFeatures] = Field(
        ...,
        min_length=1,
        description="One or more customer records to score.",
    )


class PredictionResponse(BaseModel):
    """The scored result for a single customer record."""

    prediction: int = Field(..., description="Predicted class (0=retained, 1=churned).")
    label: str = Field(..., description="Human-readable predicted class label.")
    churn_probability: float = Field(
        ..., ge=0.0, le=1.0, description="Estimated probability of churn."
    )
    risk_band: str = Field(
        ..., description="Bucketed risk level: low, medium, or high."
    )


class BatchPredictionResponse(BaseModel):
    """Scored results for a batch request, with a short summary."""

    count: int = Field(..., description="Number of records scored.")
    predicted_churn: int = Field(
        ..., description="How many records were predicted to churn."
    )
    predictions: list[PredictionResponse] = Field(
        ..., description="Per-record predictions, in request order."
    )


class HealthResponse(BaseModel):
    """Liveness and readiness information."""

    status: str = Field(..., description="'ok' when the service is ready.")
    model_loaded: bool = Field(..., description="Whether a model is loaded in memory.")
    uptime_seconds: float = Field(..., description="Seconds since process start.")
    version: str = Field(..., description="Service version.")


class FeatureDescriptor(BaseModel):
    """Description of one input feature, for the /model/info endpoint."""

    name: str
    kind: str
    description: str
    constraints: dict[str, object] = Field(default_factory=dict)


class ModelInfoResponse(BaseModel):
    """Model metadata, training provenance, and held-out metrics."""

    model_config = ConfigDict(protected_namespaces=())

    model_name: str
    model_version: str
    algorithm: str
    trained_at: str
    training_samples: int
    sklearn_version: str
    class_labels: dict[str, str]
    metrics: dict[str, float]
    features: list[FeatureDescriptor]


class MetricsResponse(BaseModel):
    """Operational metrics for the running service."""

    uptime_seconds: float
    total_requests: int
    total_predictions: int
    prediction_errors: int
    predicted_retained: int
    predicted_churned: int
    latency_ms: dict[str, float]


class ErrorResponse(BaseModel):
    """Uniform error envelope returned for handled failures."""

    detail: str
