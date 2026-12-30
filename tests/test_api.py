"""Tests for the FastAPI app in app/main.py.

The app is imported inside the ``client`` fixture (after the session
``trained_artifacts`` fixture has run) so that a model artifact exists
before the app loads it at import/startup time.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(trained_artifacts):
    from app.main import app

    with TestClient(app) as test_client:
        yield test_client


def assert_valid_prediction(payload: dict) -> None:
    assert isinstance(payload["fraud_probability"], float)
    assert 0.0 <= payload["fraud_probability"] <= 1.0
    assert payload["decision"] in {"fraud", "legitimate"}
    assert isinstance(payload["threshold"], float)
    assert 0.0 <= payload["threshold"] <= 1.0
    assert isinstance(payload["top_features"], list)


class TestHealth:
    def test_health_returns_ok(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"


class TestPredict:
    def test_predict_legitimate_transaction(self, client, legitimate_transaction):
        response = client.post("/predict", json=legitimate_transaction)
        assert response.status_code == 200

        payload = response.json()
        assert_valid_prediction(payload)
        assert payload["decision"] == "legitimate"

    def test_predict_suspicious_scores_higher_than_legitimate(
        self, client, legitimate_transaction, suspicious_transaction
    ):
        legitimate = client.post("/predict", json=legitimate_transaction)
        suspicious = client.post("/predict", json=suspicious_transaction)

        assert legitimate.status_code == 200
        assert suspicious.status_code == 200

        legitimate_payload = legitimate.json()
        suspicious_payload = suspicious.json()
        assert_valid_prediction(suspicious_payload)
        assert (
            suspicious_payload["fraud_probability"]
            > legitimate_payload["fraud_probability"]
        )

    def test_predict_response_has_request_id_header(
        self, client, legitimate_transaction
    ):
        response = client.post("/predict", json=legitimate_transaction)
        assert response.status_code == 200
        header_names = {name.lower() for name in response.headers.keys()}
        assert header_names & {"x-request-id", "request-id"}


class TestPredictBatch:
    def test_batch_returns_one_prediction_per_transaction(
        self, client, legitimate_transaction, suspicious_transaction
    ):
        response = client.post(
            "/predict/batch",
            json={"transactions": [legitimate_transaction, suspicious_transaction]},
        )
        assert response.status_code == 200

        predictions = response.json()["predictions"]
        assert len(predictions) == 2
        for prediction in predictions:
            assert_valid_prediction(prediction)
        # Order is preserved: the suspicious transaction scores higher.
        assert (
            predictions[1]["fraud_probability"]
            > predictions[0]["fraud_probability"]
        )


class TestMetrics:
    def test_metrics_exposes_prometheus_request_counter(
        self, client, legitimate_transaction
    ):
        # Generate at least one request so the counter exists.
        assert client.post("/predict", json=legitimate_transaction).status_code == 200

        response = client.get("/metrics")
        assert response.status_code == 200
        assert "fraudshield_requests_total" in response.text


class TestValidation:
    def test_missing_required_field_returns_422(
        self, client, legitimate_transaction
    ):
        payload = dict(legitimate_transaction)
        del payload["amount"]
        response = client.post("/predict", json=payload)
        assert response.status_code == 422

    def test_wrong_type_returns_422(self, client, legitimate_transaction):
        payload = dict(legitimate_transaction, amount="not-a-number")
        response = client.post("/predict", json=payload)
        assert response.status_code == 422

    def test_empty_body_returns_422(self, client):
        response = client.post("/predict", json={})
        assert response.status_code == 422
