"""Shared pytest fixtures.

A genuinely trained (but small and fast) model is produced once per test session
in a temporary directory. Fixtures then build the FastAPI app pointed at that
artifact, or at a deliberately missing path, so both the healthy and degraded
code paths can be exercised end-to-end through the real HTTP stack.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from scripts.train import serialize_model, train_model


@pytest.fixture(scope="session")
def trained_model_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Train a tiny model once and return the path to its serialized bundle."""
    model_dir = tmp_path_factory.mktemp("models")
    model_path = model_dir / "churn_model.joblib"
    pipeline, metadata = train_model(n_samples=1_500, seed=7)
    serialize_model(pipeline, metadata, model_path)
    return model_path


def _make_client(model_path: Path) -> TestClient:
    """Build a TestClient whose app loads the model at ``model_path``."""
    get_settings.cache_clear()
    settings = get_settings()
    # Repoint settings at the requested artifact without touching the real one.
    object.__setattr__(settings, "model_path", model_path)

    # Import the factory lazily so it picks up the patched settings.
    from app.main import create_app

    app = create_app()
    return TestClient(app)


@pytest.fixture()
def client(trained_model_path: Path) -> Iterator[TestClient]:
    """A TestClient backed by a loaded model."""
    with _make_client(trained_model_path) as test_client:
        yield test_client
    get_settings.cache_clear()


@pytest.fixture()
def client_without_model(tmp_path: Path) -> Iterator[TestClient]:
    """A TestClient whose model artifact is intentionally absent."""
    missing = tmp_path / "does_not_exist.joblib"
    with _make_client(missing) as test_client:
        yield test_client
    get_settings.cache_clear()


@pytest.fixture()
def sample_record() -> dict[str, object]:
    """A single valid customer record payload."""
    return {
        "tenure_months": 5,
        "monthly_charges": 92.3,
        "total_charges": 461.5,
        "support_tickets": 6,
        "contract_type": "month-to-month",
        "payment_method": "electronic-check",
        "internet_service": "fiber-optic",
        "paperless_billing": True,
        "has_dependents": False,
    }
