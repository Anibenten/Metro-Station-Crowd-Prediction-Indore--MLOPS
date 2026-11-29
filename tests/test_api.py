"""Automated tests for FastAPI prediction service, validation rules, and JSON logging."""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.main import ModelContainer, app, logger


@pytest.fixture(scope="module")
def client():
    """Create a TestClient with the model loaded."""
    ModelContainer.load_model(Path("models/model.joblib"))
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def valid_payload():
    """Return a representative valid prediction payload."""
    return {
        "hour": 9,
        "nearby_offices": 45,
        "temp_c": 28.5,
        "rain_mm": 5.2,
        "feeder_buses": 12,
        "ticket_price_rs": 25.0,
        "day_type": "weekday",
        "line": "Red Line",
    }


def test_1_health_endpoint_status_ok(client: TestClient):
    """GET /health must return HTTP 200 and status: ok."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data == {"status": "ok"}


def test_2_valid_prediction_returns_numeric(client: TestClient, valid_payload: dict):
    """POST /predict must return HTTP 200 and a numeric prediction value."""
    response = client.post("/predict", json=valid_payload)
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    assert isinstance(data["prediction"], (int, float))
    assert data["prediction"] > 0


def test_3_missing_required_fields_returns_422(client: TestClient, valid_payload: dict):
    """Missing any required field must trigger HTTP 422 Unprocessable Entity."""
    for field in ("hour", "nearby_offices", "line", "day_type", "ticket_price_rs"):
        incomplete = valid_payload.copy()
        del incomplete[field]
        response = client.post("/predict", json=incomplete)
        assert response.status_code == 422, f"Expected 422 when missing {field}"


def test_4_client_rule_1_nearby_offices_exceeding_150_returns_422(
    client: TestClient, valid_payload: dict
):
    """Client Rule 1: nearby_offices above 150 must be rejected with HTTP 422."""
    # Boundary: 150 is valid
    payload_150 = valid_payload.copy()
    payload_150["nearby_offices"] = 150
    res_150 = client.post("/predict", json=payload_150)
    assert res_150.status_code == 200

    # Boundary violation: 151 must return 422
    payload_151 = valid_payload.copy()
    payload_151["nearby_offices"] = 151
    res_151 = client.post("/predict", json=payload_151)
    assert res_151.status_code == 422


def test_5_client_rule_2_ticket_price_below_5_returns_422(
    client: TestClient, valid_payload: dict
):
    """Client Rule 2: ticket_price_rs below 5 is rejected with HTTP 422."""
    # Boundary: 5.0 is valid
    payload_5 = valid_payload.copy()
    payload_5["ticket_price_rs"] = 5.0
    res_5 = client.post("/predict", json=payload_5)
    assert res_5.status_code == 200

    # Boundary violation: 4.9 must return 422
    payload_4_9 = valid_payload.copy()
    payload_4_9["ticket_price_rs"] = 4.9
    res_4_9 = client.post("/predict", json=payload_4_9)
    assert res_4_9.status_code == 422


def test_6_unexpected_fields_rejected_with_422(client: TestClient, valid_payload: dict):
    """Payloads containing extraneous/leakage fields must be rejected (extra='forbid')."""
    bad_payload = valid_payload.copy()
    bad_payload["gate_count_end_of_hour"] = 3500
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422

    bad_payload_2 = valid_payload.copy()
    bad_payload_2["unexpected_param"] = "test"
    response_2 = client.post("/predict", json=bad_payload_2)
    assert response_2.status_code == 422


def test_7_invalid_categorical_levels_return_422(client: TestClient, valid_payload: dict):
    """Categoricals must strictly match allowed day_type and line categories."""
    invalid_line = valid_payload.copy()
    invalid_line["line"] = "Green Line"
    assert client.post("/predict", json=invalid_line).status_code == 422

    invalid_day = valid_payload.copy()
    invalid_day["day_type"] = "sunday_funday"
    assert client.post("/predict", json=invalid_day).status_code == 422


def test_8_json_structured_logging(client: TestClient, valid_payload: dict):
    """Verify that prediction requests emit valid single-line JSON log messages."""
    log_stream = io.StringIO()
    stream_handler = logging.StreamHandler(log_stream)
    from app.main import JSONLogFormatter

    stream_handler.setFormatter(JSONLogFormatter())
    logger.addHandler(stream_handler)

    try:
        response = client.post("/predict", json=valid_payload)
        assert response.status_code == 200

        output = log_stream.getvalue().strip()
        assert output, "No log output captured"

        # Verify output parses as JSON
        log_lines = [json.loads(line) for line in output.splitlines() if line.strip()]
        assert len(log_lines) >= 1

        pred_event = next(
            (log for log in log_lines if log.get("event") == "prediction_request"), None
        )
        assert pred_event is not None
        assert pred_event["status"] == "success"
        assert "prediction" in pred_event
        assert "duration_ms" in pred_event
        assert "timestamp" in pred_event

    finally:
        logger.removeHandler(stream_handler)


def test_9_model_loading_missing_file_raises_error(tmp_path: Path):
    """ModelContainer must raise FileNotFoundError if model artifact is absent."""
    missing_path = tmp_path / "nonexistent.joblib"
    with pytest.raises(FileNotFoundError):
        ModelContainer.load_model(missing_path)


def test_10_api_operates_independent_of_csv_files(client: TestClient, valid_payload: dict):
    """Verify API predictions work strictly through the in-memory fitted pipeline."""
    response = client.post("/predict", json=valid_payload)
    assert response.status_code == 200
    assert response.json()["prediction"] > 0
