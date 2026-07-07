# FastAPI ML Service — Customer Churn Inference

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.139-009688)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E)
![Tests](https://img.shields.io/badge/tests-36%20passing-brightgreen)
![License](https://img.shields.io/badge/license-MIT-green)

A production-style **machine-learning inference microservice**. It trains a
scikit-learn pipeline on a realistic synthetic customer dataset, serializes it
with joblib, and serves it over a typed, validated HTTP API built with FastAPI.

The service is designed the way a real ML platform team would build it: the model
is loaded **once** at startup and shared across requests, every request is
validated against a strict schema before it reaches the model, a missing model
**degrades gracefully** instead of crashing the process, and the running service
reports its own **health, model provenance, and latency metrics**.

---

## Why this project is interesting

- **One source of truth for the feature contract.** The feature specification
  (`app/features.py`) is imported by both the training script and the request
  validator, so the data the model was trained on and the data it is served can
  never silently drift apart.
- **Preprocessing lives inside the model.** Scaling and one-hot encoding are part
  of a single scikit-learn `Pipeline`, so there is no separate, drift-prone
  feature-engineering step at serving time.
- **Graceful degradation.** If no model artifact is present, the service still
  starts, `/health` reports `model_loaded: false`, and prediction endpoints
  return a clean `503` — no stack traces, no crash loop.
- **Self-contained and offline.** All training data is generated synthetically
  with a documented, seedable process. No external dataset or third-party API is
  required to build, train, test, or run the service.

---

## Features

| Area | What you get |
| --- | --- |
| **Model** | Gradient-boosting (or random-forest) classifier in a full preprocessing pipeline |
| **Training** | Seedable synthetic data generator + stratified train/test split + held-out evaluation |
| **Validation** | Pydantic v2 models with range, enum, and unknown-field rejection (`422`) |
| **Single & batch inference** | `/predict` and `/predict/batch` with a configurable batch-size cap (`413`) |
| **Introspection** | `/model/info` exposes algorithm, training provenance, and metrics |
| **Observability** | `/metrics` reports request counts, prediction outcomes, and latency percentiles |
| **Ops** | `/health` liveness/readiness probe; structured logging |
| **Delivery** | Multi-stage Dockerfile that trains the model at build time; pinned requirements |
| **Testing** | 36 pytest cases: end-to-end HTTP tests plus unit tests for the scoring and metrics logic |

---

## The model

The service predicts whether a telecom-style customer will **churn**. The
synthetic generator encodes well-known churn drivers (short tenure,
month-to-month contracts, electronic-check payment, high monthly charges, and
frequent support tickets increase churn; long tenure, multi-year contracts, and
dependents reduce it), so the model learns genuine, explainable signal.

Held-out performance on a 20,000-sample dataset (seed 42), with 20% (4,000
records) reserved for evaluation:

| Metric | Score |
| --- | --- |
| ROC AUC | 0.825 |
| Accuracy | 0.786 |
| Precision | 0.689 |
| Recall | 0.492 |
| F1 | 0.574 |

### Input features

| Feature | Type | Domain |
| --- | --- | --- |
| `tenure_months` | integer | 0–120 |
| `monthly_charges` | float | 0–500 (USD) |
| `total_charges` | float | 0–60000 (USD) |
| `support_tickets` | integer | 0–50 |
| `contract_type` | categorical | month-to-month, one-year, two-year |
| `payment_method` | categorical | electronic-check, mailed-check, bank-transfer, credit-card |
| `internet_service` | categorical | dsl, fiber-optic, none |
| `paperless_billing` | boolean | true / false |
| `has_dependents` | boolean | true / false |

---

## API

```
GET  /health          Liveness/readiness + whether a model is loaded
GET  /model/info      Model metadata, provenance, and held-out metrics
POST /predict         Score a single customer record
POST /predict/batch   Score many records in one vectorized call
GET  /metrics         Request counts, prediction outcomes, latency percentiles
GET  /docs            Interactive OpenAPI (Swagger) UI
```

### Example: single prediction

```bash
curl -s -X POST localhost:8000/predict \
  -H 'content-type: application/json' \
  -d '{
        "tenure_months": 3,
        "monthly_charges": 95.5,
        "total_charges": 286.5,
        "support_tickets": 8,
        "contract_type": "month-to-month",
        "payment_method": "electronic-check",
        "internet_service": "fiber-optic",
        "paperless_billing": true,
        "has_dependents": false
      }'
```

```json
{
  "prediction": 1,
  "label": "churned",
  "churn_probability": 0.9609,
  "risk_band": "high"
}
```

### Example: metrics snapshot

```json
{
  "uptime_seconds": 1.7,
  "total_requests": 2,
  "total_predictions": 2,
  "prediction_errors": 0,
  "predicted_retained": 1,
  "predicted_churned": 1,
  "latency_ms": { "count": 2, "mean": 16.36, "p50": 9.03, "p95": 23.68, "p99": 23.68, "max": 23.68 }
}
```

### Request lifecycle

```
   HTTP request
        │
        ▼
 ┌──────────────┐   invalid    ┌───────────────┐
 │  Pydantic    │─────────────▶│  422 response │
 │  validation  │              └───────────────┘
 └──────┬───────┘
        │ valid
        ▼
 ┌──────────────┐  no model    ┌───────────────┐
 │ ModelService │─────────────▶│  503 response │
 │  .predict()  │              └───────────────┘
 └──────┬───────┘
        │ scored
        ▼
 ┌──────────────┐
 │   Metrics    │  count + latency
 │   registry   │
 └──────┬───────┘
        ▼
   JSON response
```

---

## Tech stack

- **Python 3.11+**
- **FastAPI** + **Uvicorn** — ASGI web framework and server
- **Pydantic v2** / **pydantic-settings** — request validation and configuration
- **scikit-learn** — preprocessing + gradient-boosting pipeline
- **joblib** — model serialization
- **NumPy** / **pandas** — synthetic data generation and vectorized scoring
- **pytest** + **httpx** — end-to-end tests through FastAPI's `TestClient`
- **Docker** — multi-stage build that trains the model at image-build time

---

## Getting started

### 1. Create a virtual environment and install dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

### 2. Train the model

```bash
python -m scripts.train --samples 20000 --seed 42
# writes models/churn_model.joblib
```

Training options:

```bash
python -m scripts.train --help
#   --samples     number of synthetic samples (default 20000)
#   --seed        random seed (default 42)
#   --algorithm   gradient_boosting | random_forest
#   --output      destination path for the .joblib bundle
```

### 3. Run the service

```bash
uvicorn app.main:app --reload
# open http://localhost:8000/docs
```

If you start the service **before** training a model, it will boot in a degraded
state: `/health` returns `model_loaded: false` and prediction calls return `503`.
Train a model and restart to enable scoring.

### 4. Run with Docker

```bash
docker build -t fastapi-ml-service .
docker run --rm -p 8000:8000 fastapi-ml-service
```

The image trains the model during the build, so the container is ready to serve
predictions the moment it starts.

---

## Configuration

All settings are environment variables prefixed with `ML_SERVICE_` (or a `.env`
file). Everything has a sensible default.

| Variable | Default | Description |
| --- | --- | --- |
| `ML_SERVICE_MODEL_PATH` | `models/churn_model.joblib` | Path to the serialized model bundle |
| `ML_SERVICE_MAX_BATCH_SIZE` | `500` | Maximum records per batch request |
| `ML_SERVICE_LATENCY_WINDOW` | `1000` | Latency samples retained for percentiles |
| `ML_SERVICE_LOG_LEVEL` | `INFO` | Root logging level |
| `ML_SERVICE_ENVIRONMENT` | `development` | Deployment environment label |

---

## Testing

```bash
pytest
```

The end-to-end suite trains a small but genuine model once per session in a
temporary directory, then drives the real API through FastAPI's `TestClient`; a
companion unit suite pins down the pure logic in isolation. Together they cover:

- health, both with and without a loaded model;
- model-info metadata and metric shape;
- single- and batch-prediction response shape and semantics;
- request validation (missing fields, out-of-range values, invalid categories,
  unknown fields, wrong types → `422`);
- batch size limits (`413`) and empty batches (`422`);
- graceful `503` behavior when no model is present;
- metrics accounting for predictions, latency, and errors;
- risk-band thresholds, latency-percentile math, and the feature contract.

Run just the fast unit tests with `pytest tests/test_units.py`.

---

## Project structure

```
fastapi-ml-service/
├── app/
│   ├── __init__.py           # package version
│   ├── main.py               # FastAPI app, routes, lifespan, error handlers
│   ├── config.py             # environment-driven settings
│   ├── features.py           # canonical feature specification (single source of truth)
│   ├── schemas.py            # Pydantic request/response models
│   ├── model_service.py      # model loading + inference orchestration
│   ├── metrics.py            # thread-safe in-process metrics registry
│   └── logging_config.py     # centralized logging setup
├── scripts/
│   └── train.py              # synthetic data + training + evaluation + serialization
├── tests/
│   ├── conftest.py           # fixtures: trains a tiny model, builds test clients
│   ├── test_api.py           # end-to-end API tests
│   └── test_units.py         # unit tests for risk bands, metrics, feature schema
├── models/                   # serialized artifacts (gitignored)
├── Dockerfile                # multi-stage build; trains model at build time
├── requirements.txt          # runtime dependencies (pinned)
├── requirements-dev.txt      # + test dependencies
├── pyproject.toml            # pytest / tooling configuration
├── LICENSE
└── README.md
```

---

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 mooceanstudio.
