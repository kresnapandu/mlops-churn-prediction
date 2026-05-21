"""FastAPI serving layer for the Olist churn prediction model."""
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mlflow.pyfunc
import pandas as pd
import yaml
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from loguru import logger
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel

from src.data.features import FEATURE_COLS, transform_only

# ---------------------------------------------------------------------------
# Prometheus metrics
# ---------------------------------------------------------------------------
predict_duration_seconds = Histogram(
    "predict_duration_seconds",
    "End-to-end prediction latency in seconds",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
)
predict_requests_total = Counter(
    "predict_requests_total",
    "Total number of prediction requests",
)
predict_errors_total = Counter(
    "predict_errors_total",
    "Total number of failed prediction requests",
)

# ---------------------------------------------------------------------------
# Global state
# ---------------------------------------------------------------------------
_state: dict[str, Any] = {
    "model": None,
    "model_version": "unknown",
    "started_at": None,
}

MODEL_NAME = "ChurnPredictionModel"
LOCAL_MODEL_PATH = Path("models")
PIPELINE_PATH = Path("models/feature_pipeline.pkl")


def _load_params(params_path: str = "params.yaml") -> dict:
    """Load params.yaml."""
    with open(params_path) as f:
        return yaml.safe_load(f)


def _risk_level(probability: float) -> str:
    """Map churn probability to a human-readable risk tier."""
    if probability < 0.3:
        return "low"
    if probability <= 0.7:
        return "medium"
    return "high"


def _load_model() -> tuple[Any, str]:
    """Try MLflow registry (Production stage), fall back to local models/ directory."""
    params = _load_params()
    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])

    try:
        model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}/Production")
        client = mlflow.tracking.MlflowClient()
        versions = client.get_latest_versions(MODEL_NAME, stages=["Production"])
        version = versions[0].version if versions else "production"
        logger.info("Loaded MLflow registry model '{}' version {}", MODEL_NAME, version)
        return model, str(version)
    except Exception as exc:
        logger.warning("MLflow registry load failed ({}), trying local fallback", exc)

    candidates = sorted(LOCAL_MODEL_PATH.glob("**/MLmodel"))
    if candidates:
        local_path = str(candidates[-1].parent)
        model = mlflow.pyfunc.load_model(local_path)
        logger.info("Loaded local model from {}", local_path)
        return model, "local"

    raise RuntimeError(
        f"No Production model in MLflow registry and no MLmodel found under {LOCAL_MODEL_PATH}"
    )


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup; start degraded if no model is available yet."""
    _state["started_at"] = time.monotonic()
    try:
        model, version = _load_model()
        _state["model"] = model
        _state["model_version"] = version
        logger.info("API ready — model version {}", version)
    except RuntimeError as exc:
        logger.warning("No model loaded at startup ({}). API starting in degraded mode.", exc)
    yield
    logger.info("API shutting down")


app = FastAPI(title="Churn Prediction API", version="1.0.0", lifespan=lifespan)


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class ChurnRequest(BaseModel):
    customer_id: str
    total_orders: float
    total_spend: float
    avg_review_score: float
    avg_delivery_delay_days: float
    unique_categories: float
    cancel_rate: float


class ChurnResponse(BaseModel):
    customer_id: str
    churn_prediction: int
    churn_probability: float
    risk_level: str
    model_version: str
    latency_ms: float


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.post("/predict", response_model=ChurnResponse)
async def predict(request: ChurnRequest) -> ChurnResponse:
    """Predict churn probability for a single customer."""
    predict_requests_total.inc()
    t0 = time.perf_counter()

    try:
        model = _state["model"]
        if model is None:
            raise HTTPException(status_code=503, detail="Model not loaded")

        raw = pd.DataFrame([{col: getattr(request, col) for col in FEATURE_COLS}])
        X = transform_only(raw, pipeline_path=PIPELINE_PATH)

        raw_model = model._model_impl
        churn_probability = float(raw_model.predict_proba(X)[0, 1])
        churn_prediction = int(churn_probability >= 0.5)
        risk = _risk_level(churn_probability)

    except HTTPException:
        predict_errors_total.inc()
        raise
    except Exception as exc:
        predict_errors_total.inc()
        logger.exception("Prediction error for customer {}: {}", request.customer_id, exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    latency_s = time.perf_counter() - t0
    latency_ms = latency_s * 1000
    predict_duration_seconds.observe(latency_s)

    logger.info(
        "predict | ts={} customer_id={} churn_probability={:.4f} risk_level={} latency_ms={:.2f}",
        datetime.now(timezone.utc).isoformat(),
        request.customer_id,
        churn_probability,
        risk,
        latency_ms,
    )

    return ChurnResponse(
        customer_id=request.customer_id,
        churn_prediction=churn_prediction,
        churn_probability=round(churn_probability, 6),
        risk_level=risk,
        model_version=_state["model_version"],
        latency_ms=round(latency_ms, 3),
    )


@app.get("/health")
async def health() -> dict:
    """Return service health and uptime."""
    started_at = _state["started_at"]
    uptime = round(time.monotonic() - started_at, 1) if started_at is not None else 0.0
    return {
        "status": "ok" if _state["model"] is not None else "degraded",
        "model_version": _state["model_version"],
        "uptime_seconds": uptime,
    }


@app.get("/metrics", response_class=PlainTextResponse)
async def metrics() -> PlainTextResponse:
    """Expose Prometheus metrics in text format."""
    return PlainTextResponse(
        content=generate_latest().decode("utf-8"),
        media_type=CONTENT_TYPE_LATEST,
    )
