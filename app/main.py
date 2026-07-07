"""FastAPI application: churn inference microservice.

Exposes health, model metadata, single and batch prediction, and operational
metrics endpoints. The trained pipeline is loaded once at startup via the
lifespan handler and shared across requests through application state.
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse

from app import __version__
from app.config import Settings, get_settings
from app.features import CLASS_LABELS, FEATURE_SCHEMA
from app.logging_config import configure_logging
from app.metrics import MetricsRegistry
from app.model_service import ModelNotLoadedError, ModelService
from app.schemas import (
    BatchPredictionResponse,
    BatchPredictRequest,
    CustomerFeatures,
    FeatureDescriptor,
    HealthResponse,
    MetricsResponse,
    ModelInfoResponse,
    PredictionResponse,
)

logger = logging.getLogger(__name__)


def _build_feature_descriptors() -> list[FeatureDescriptor]:
    """Describe every input feature for the /model/info response."""
    descriptors: list[FeatureDescriptor] = []
    for feat in FEATURE_SCHEMA.numeric:
        descriptors.append(
            FeatureDescriptor(
                name=feat.name,
                kind="integer" if feat.is_integer else "numeric",
                description=feat.description,
                constraints={
                    "minimum": feat.minimum,
                    "maximum": feat.maximum,
                    "unit": feat.unit,
                },
            )
        )
    for cat in FEATURE_SCHEMA.categorical:
        descriptors.append(
            FeatureDescriptor(
                name=cat.name,
                kind="categorical",
                description=cat.description,
                constraints={"categories": list(cat.categories)},
            )
        )
    for boolean in FEATURE_SCHEMA.boolean:
        descriptors.append(
            FeatureDescriptor(
                name=boolean.name,
                kind="boolean",
                description=boolean.description,
                constraints={},
            )
        )
    return descriptors


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the model and initialize shared state at startup."""
    settings: Settings = get_settings()
    configure_logging(settings.log_level)

    model_service = ModelService()
    model_service.load(settings.model_path)

    app.state.settings = settings
    app.state.model_service = model_service
    app.state.metrics = MetricsRegistry(latency_window=settings.latency_window)

    logger.info(
        "%s ready (env=%s, model_loaded=%s)",
        settings.app_name,
        settings.environment,
        model_service.is_loaded,
    )
    yield
    logger.info("Shutting down %s", settings.app_name)


def create_app() -> FastAPI:
    """Application factory: build and configure the FastAPI instance."""
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        summary="Serve a trained scikit-learn churn model over HTTP.",
        description=(
            "A production-style machine-learning inference microservice. It "
            "loads a serialized scikit-learn pipeline at startup and exposes "
            "validated single and batch prediction endpoints alongside health, "
            "model-metadata, and operational-metrics routes."
        ),
        lifespan=lifespan,
    )

    def get_model_service(request: Request) -> ModelService:
        return request.app.state.model_service

    def get_metrics(request: Request) -> MetricsRegistry:
        return request.app.state.metrics

    @app.exception_handler(ModelNotLoadedError)
    async def _model_not_loaded_handler(
        request: Request, exc: ModelNotLoadedError
    ) -> JSONResponse:
        """Return 503 when scoring is attempted with no model available."""
        request.app.state.metrics.record_error()
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "detail": (
                    "Model is not loaded. Train and serialize a model with "
                    "'python -m scripts.train' before requesting predictions."
                )
            },
        )

    @app.get("/", include_in_schema=False)
    async def root() -> dict[str, str]:
        return {
            "service": settings.app_name,
            "version": __version__,
            "docs": "/docs",
        }

    @app.get("/health", response_model=HealthResponse, tags=["operations"])
    async def health(request: Request) -> HealthResponse:
        """Liveness and readiness probe."""
        svc = get_model_service(request)
        metrics = get_metrics(request)
        return HealthResponse(
            status="ok",
            model_loaded=svc.is_loaded,
            uptime_seconds=round(metrics.uptime_seconds(), 3),
            version=__version__,
        )

    @app.get(
        "/model/info",
        response_model=ModelInfoResponse,
        tags=["model"],
        responses={503: {"description": "No model is loaded."}},
    )
    async def model_info(request: Request) -> ModelInfoResponse:
        """Return model metadata, provenance, and held-out evaluation metrics."""
        svc = get_model_service(request)
        if not svc.is_loaded:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model is not loaded.",
            )
        meta = svc.metadata
        return ModelInfoResponse(
            model_name=meta["model_name"],
            model_version=meta["model_version"],
            algorithm=meta["algorithm"],
            trained_at=meta["trained_at"],
            training_samples=meta["training_samples"],
            sklearn_version=meta["sklearn_version"],
            class_labels={str(k): v for k, v in CLASS_LABELS.items()},
            metrics=meta["metrics"],
            features=_build_feature_descriptors(),
        )

    @app.post(
        "/predict",
        response_model=PredictionResponse,
        tags=["inference"],
        responses={503: {"description": "No model is loaded."}},
    )
    async def predict(
        payload: CustomerFeatures, request: Request
    ) -> PredictionResponse:
        """Score a single customer record for churn risk."""
        svc = get_model_service(request)
        metrics = get_metrics(request)
        metrics.record_request()

        started = time.perf_counter()
        result = svc.predict_one(payload.to_ordered_row())
        elapsed_ms = (time.perf_counter() - started) * 1000
        metrics.record_prediction(result["prediction"], elapsed_ms)
        return PredictionResponse(**result)

    @app.post(
        "/predict/batch",
        response_model=BatchPredictionResponse,
        tags=["inference"],
        responses={
            413: {"description": "Batch exceeds the configured maximum size."},
            503: {"description": "No model is loaded."},
        },
    )
    async def predict_batch(
        payload: BatchPredictRequest, request: Request
    ) -> BatchPredictionResponse:
        """Score many customer records in a single vectorized call."""
        svc = get_model_service(request)
        metrics = get_metrics(request)

        if len(payload.records) > settings.max_batch_size:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=(
                    f"Batch size {len(payload.records)} exceeds the maximum of "
                    f"{settings.max_batch_size}."
                ),
            )

        metrics.record_request()
        rows = [record.to_ordered_row() for record in payload.records]

        started = time.perf_counter()
        results = svc.predict_many(rows)
        elapsed_ms = (time.perf_counter() - started) * 1000
        metrics.record_batch([r["prediction"] for r in results], elapsed_ms)

        predictions = [PredictionResponse(**r) for r in results]
        return BatchPredictionResponse(
            count=len(predictions),
            predicted_churn=sum(1 for p in predictions if p.prediction == 1),
            predictions=predictions,
        )

    @app.get("/metrics", response_model=MetricsResponse, tags=["operations"])
    async def metrics_endpoint(request: Request) -> MetricsResponse:
        """Return operational metrics: counts, outcomes, and latency."""
        snapshot = get_metrics(request).snapshot()
        return MetricsResponse(**snapshot)

    return app


app = create_app()
