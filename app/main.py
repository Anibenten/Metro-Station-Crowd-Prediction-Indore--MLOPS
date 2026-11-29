"""FastAPI prediction service for MP042 Metro Station Crowd Prediction (Indore)."""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, status
import joblib
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
import yaml


# --- Structured JSON Logging Setup ---

class JSONLogFormatter(logging.Formatter):
    """Format log records as single-line JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        log_entry: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for attr in ("event", "status", "duration_ms", "prediction", "client_ip", "path"):
            if hasattr(record, attr):
                log_entry[attr] = getattr(record, attr)
        return json.dumps(log_entry)


def setup_logger(name: str = "metro_crowd_api") -> logging.Logger:
    """Configure stdout JSON stream handler for structured application logging."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    # Avoid duplicate handlers on reloads
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JSONLogFormatter())
        logger.addHandler(handler)
    return logger


logger = setup_logger()


# --- Pydantic Request / Response Schemas ---

class PredictRequest(BaseModel):
    """Input payload for station crowd prediction with strict client rules."""

    model_config = ConfigDict(extra="forbid")

    hour: int = Field(..., ge=0, le=23, description="Hour of the day (0-23)")
    nearby_offices: int = Field(
        ...,
        ge=0,
        le=150,
        description="Offices within 1 km (Client Rule 1: values > 150 rejected)",
    )
    temp_c: float = Field(..., description="Ambient temperature in degrees Celsius")
    rain_mm: float = Field(..., ge=0.0, description="Rainfall in the last hour in millimeters")
    feeder_buses: int = Field(..., ge=0, description="Feeder buses arriving in the hour")
    ticket_price_rs: float = Field(
        ...,
        ge=5.0,
        description="Average ticket fare in rupees (Client Rule 2: values < 5 rejected)",
    )
    day_type: Literal["weekday", "weekend", "holiday"] = Field(
        ..., description="Type of day"
    )
    line: Literal["Red Line", "Blue Line", "Yellow Line"] = Field(
        ..., description="Metro line name"
    )


class PredictResponse(BaseModel):
    """Output prediction of entries per hour."""

    prediction: float = Field(..., description="Predicted passenger entries for the hour")


class HealthResponse(BaseModel):
    """Service health response."""

    status: str = "ok"


# --- Model Management & Application Lifecycle ---

class ModelContainer:
    """Thread-safe holder for loaded scikit-learn model pipeline."""

    model: Any | None = None
    model_path: Path = Path("models/model.joblib")

    @classmethod
    def load_model(cls, path: str | Path | None = None) -> Any:
        if path is not None:
            target_path = Path(path)
        else:
            target_path = cls.model_path
            if not target_path.exists():
                params_file = Path("params.yaml")
                if params_file.exists():
                    try:
                        cfg = yaml.safe_load(params_file.read_text(encoding="utf-8"))
                        cfg_path = Path(cfg.get("outputs", {}).get("model_path", "models/model.joblib"))
                        if cfg_path.exists():
                            target_path = cfg_path
                    except Exception:
                        pass

        if not target_path.exists():
            err_msg = f"Model artifact not found at {target_path}"
            logger.error(err_msg, extra={"event": "model_load_failure", "status": "error"})
            raise FileNotFoundError(err_msg)

        try:
            cls.model = joblib.load(target_path)
            cls.model_path = target_path
            logger.info(
                f"Model pipeline successfully loaded from {target_path}",
                extra={"event": "model_loaded", "status": "ok"},
            )
            return cls.model
        except Exception as exc:
            err_msg = f"Failed to deserialize model from {target_path}: {exc}"
            logger.error(err_msg, extra={"event": "model_load_error", "status": "error"})
            raise RuntimeError(err_msg) from exc


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context loading the model at startup."""
    try:
        ModelContainer.load_model()
    except Exception as exc:
        logger.warning(
            f"Startup model load deferred: {exc}",
            extra={"event": "startup_model_notice", "status": "warning"},
        )
    yield


app = FastAPI(
    title="Metro Station Crowd Prediction API",
    description="Indore Metro Rail Corporation - Hourly Station Crowd Forecasting (MP042)",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse, tags=["Monitoring"])
def health_check() -> HealthResponse:
    """Lightweight readiness/liveness health check."""
    return HealthResponse(status="ok")


@app.post("/predict", response_model=PredictResponse, tags=["Inference"])
def predict(payload: PredictRequest) -> PredictResponse:
    """Predict hourly station passenger entries (entries_per_hour)."""
    start_time = time.perf_counter()

    if ModelContainer.model is None:
        try:
            ModelContainer.load_model()
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Prediction model is not initialized or unavailable.",
            ) from exc

    # Transform input into a DataFrame matching expected feature names & order
    feature_dict = {
        "hour": [payload.hour],
        "nearby_offices": [payload.nearby_offices],
        "temp_c": [payload.temp_c],
        "rain_mm": [payload.rain_mm],
        "feeder_buses": [payload.feeder_buses],
        "ticket_price_rs": [payload.ticket_price_rs],
        "day_type": [payload.day_type],
        "line": [payload.line],
    }
    input_df = pd.DataFrame(feature_dict)

    try:
        raw_pred = ModelContainer.model.predict(input_df)[0]
        prediction_val = float(raw_pred)
        duration_ms = round((time.perf_counter() - start_time) * 1000, 2)

        # Structured JSON audit log (stdout) without personal data or raw body
        logger.info(
            "Prediction computed successfully",
            extra={
                "event": "prediction_request",
                "status": "success",
                "duration_ms": duration_ms,
                "prediction": round(prediction_val, 2),
                "path": "/predict",
            },
        )
        return PredictResponse(prediction=prediction_val)

    except Exception as exc:
        duration_ms = round((time.perf_counter() - start_time) * 1000, 2)
        logger.error(
            "Error evaluating model pipeline",
            extra={
                "event": "prediction_failure",
                "status": "error",
                "duration_ms": duration_ms,
                "path": "/predict",
            },
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal error while computing prediction.",
        ) from exc
