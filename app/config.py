"""Runtime configuration, loaded from environment variables.

Settings are resolved once at import time and cached. Every value has a sane
default so the service runs with zero configuration in development, while still
being fully overridable in production via environment variables (or a ``.env``
file).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Repository root (two levels up from this file: app/config.py -> repo root).
BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application settings sourced from the environment."""

    model_config = SettingsConfigDict(
        env_prefix="ML_SERVICE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = Field(
        default="Churn Inference Service",
        description="Human-readable service name shown in the API docs.",
    )
    environment: str = Field(
        default="development",
        description="Deployment environment (development, staging, production).",
    )

    # Path to the serialized model artifact produced by scripts/train.py.
    model_path: Path = Field(
        default=BASE_DIR / "models" / "churn_model.joblib",
        description="Filesystem path to the joblib model bundle.",
    )

    # Maximum number of records accepted by the /predict/batch endpoint.
    max_batch_size: int = Field(
        default=500,
        ge=1,
        le=10_000,
        description="Upper bound on records per batch request.",
    )

    # Number of latency samples retained for percentile calculations.
    latency_window: int = Field(
        default=1_000,
        ge=10,
        le=100_000,
        description="Ring-buffer size for latency percentile estimation.",
    )

    log_level: str = Field(default="INFO", description="Root logging level.")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached application settings singleton."""
    return Settings()
