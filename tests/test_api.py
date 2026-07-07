"""End-to-end tests for the inference API via FastAPI's TestClient."""

from __future__ import annotations

import copy

from fastapi.testclient import TestClient


class TestHealth:
    def test_health_reports_ready_with_model(self, client: TestClient) -> None:
        response = client.get("/health")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True
        assert body["uptime_seconds"] >= 0
        assert body["version"]

    def test_health_ok_without_model(self, client_without_model: TestClient) -> None:
        response = client_without_model.get("/health")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is False


class TestModelInfo:
    def test_model_info_exposes_metadata_and_metrics(self, client: TestClient) -> None:
        response = client.get("/model/info")
        assert response.status_code == 200
        body = response.json()
        assert body["model_name"] == "customer-churn-classifier"
        assert body["algorithm"] == "gradient_boosting"
        assert body["training_samples"] > 0
        assert set(body["metrics"]) >= {"accuracy", "precision", "recall", "f1", "roc_auc"}
        assert 0.0 <= body["metrics"]["roc_auc"] <= 1.0
        assert body["class_labels"] == {"0": "retained", "1": "churned"}
        # Every declared feature is described.
        feature_names = {f["name"] for f in body["features"]}
        assert "tenure_months" in feature_names
        assert "contract_type" in feature_names

    def test_model_info_unavailable_without_model(
        self, client_without_model: TestClient
    ) -> None:
        response = client_without_model.get("/model/info")
        assert response.status_code == 503


class TestPredict:
    def test_predict_returns_valid_shape(
        self, client: TestClient, sample_record: dict[str, object]
    ) -> None:
        response = client.post("/predict", json=sample_record)
        assert response.status_code == 200
        body = response.json()
        assert set(body) == {"prediction", "label", "churn_probability", "risk_band"}
        assert body["prediction"] in (0, 1)
        assert body["label"] in ("retained", "churned")
        assert 0.0 <= body["churn_probability"] <= 1.0
        assert body["risk_band"] in ("low", "medium", "high")

    def test_prediction_and_label_agree(
        self, client: TestClient, sample_record: dict[str, object]
    ) -> None:
        body = client.post("/predict", json=sample_record).json()
        expected_label = "churned" if body["prediction"] == 1 else "retained"
        assert body["label"] == expected_label

    def test_high_risk_profile_scores_higher_than_loyal_profile(
        self, client: TestClient, sample_record: dict[str, object]
    ) -> None:
        loyal = copy.deepcopy(sample_record)
        loyal.update(
            {
                "tenure_months": 68,
                "monthly_charges": 25.0,
                "total_charges": 1700.0,
                "support_tickets": 0,
                "contract_type": "two-year",
                "payment_method": "credit-card",
                "internet_service": "none",
                "paperless_billing": False,
                "has_dependents": True,
            }
        )
        risky = client.post("/predict", json=sample_record).json()
        calm = client.post("/predict", json=loyal).json()
        assert risky["churn_probability"] > calm["churn_probability"]

    def test_predict_unavailable_without_model(
        self, client_without_model: TestClient, sample_record: dict[str, object]
    ) -> None:
        response = client_without_model.post("/predict", json=sample_record)
        assert response.status_code == 503
        assert "not loaded" in response.json()["detail"].lower()


class TestValidation:
    def test_missing_field_rejected(
        self, client: TestClient, sample_record: dict[str, object]
    ) -> None:
        payload = copy.deepcopy(sample_record)
        del payload["tenure_months"]
        response = client.post("/predict", json=payload)
        assert response.status_code == 422

    def test_out_of_range_value_rejected(
        self, client: TestClient, sample_record: dict[str, object]
    ) -> None:
        payload = copy.deepcopy(sample_record)
        payload["tenure_months"] = 999
        response = client.post("/predict", json=payload)
        assert response.status_code == 422

    def test_invalid_category_rejected(
        self, client: TestClient, sample_record: dict[str, object]
    ) -> None:
        payload = copy.deepcopy(sample_record)
        payload["contract_type"] = "lifetime"
        response = client.post("/predict", json=payload)
        assert response.status_code == 422

    def test_unknown_field_rejected(
        self, client: TestClient, sample_record: dict[str, object]
    ) -> None:
        payload = copy.deepcopy(sample_record)
        payload["unexpected"] = "surprise"
        response = client.post("/predict", json=payload)
        assert response.status_code == 422

    def test_wrong_type_rejected(
        self, client: TestClient, sample_record: dict[str, object]
    ) -> None:
        payload = copy.deepcopy(sample_record)
        payload["monthly_charges"] = "expensive"
        response = client.post("/predict", json=payload)
        assert response.status_code == 422


class TestBatchPredict:
    def test_batch_returns_prediction_per_record(
        self, client: TestClient, sample_record: dict[str, object]
    ) -> None:
        payload = {"records": [sample_record, sample_record, sample_record]}
        response = client.post("/predict/batch", json=payload)
        assert response.status_code == 200
        body = response.json()
        assert body["count"] == 3
        assert len(body["predictions"]) == 3
        assert 0 <= body["predicted_churn"] <= 3
        for item in body["predictions"]:
            assert set(item) == {"prediction", "label", "churn_probability", "risk_band"}

    def test_empty_batch_rejected(self, client: TestClient) -> None:
        response = client.post("/predict/batch", json={"records": []})
        assert response.status_code == 422

    def test_batch_over_limit_rejected(
        self, client: TestClient, sample_record: dict[str, object]
    ) -> None:
        payload = {"records": [sample_record] * 501}
        response = client.post("/predict/batch", json=payload)
        assert response.status_code == 413

    def test_batch_unavailable_without_model(
        self, client_without_model: TestClient, sample_record: dict[str, object]
    ) -> None:
        response = client_without_model.post(
            "/predict/batch", json={"records": [sample_record]}
        )
        assert response.status_code == 503


class TestMetrics:
    def test_metrics_track_predictions(
        self, client: TestClient, sample_record: dict[str, object]
    ) -> None:
        before = client.get("/metrics").json()
        client.post("/predict", json=sample_record)
        client.post("/predict/batch", json={"records": [sample_record, sample_record]})
        after = client.get("/metrics").json()

        assert after["total_predictions"] == before["total_predictions"] + 3
        assert after["total_requests"] >= before["total_requests"] + 2
        assert (
            after["predicted_retained"] + after["predicted_churned"]
            == after["total_predictions"]
        )
        assert after["latency_ms"]["count"] >= 3

    def test_metrics_count_errors_when_model_missing(
        self, client_without_model: TestClient, sample_record: dict[str, object]
    ) -> None:
        client_without_model.post("/predict", json=sample_record)
        metrics = client_without_model.get("/metrics").json()
        assert metrics["prediction_errors"] >= 1
