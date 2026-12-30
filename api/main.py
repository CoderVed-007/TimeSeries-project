from collections import deque
from contextlib import asynccontextmanager
import json
import logging
import math
import os
import threading
import time
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from modeling.predict import DualMaintenanceMonitor

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("predictive_maintenance")

ALERT_CONFIG_PATH = os.getenv("ALERT_CONFIG_PATH", "models/alert_config.json")
DEFAULT_THRESHOLD = 0.89
DEFAULT_SEQ_LEN = 24
IS_PROD = os.getenv("ENV", "development").lower() == "production"
RATE_LIMIT_MAX_REQ = int(os.getenv("RATE_LIMIT_MAX_REQ", "150"))
RATE_LIMIT_WINDOW_SEC = int(os.getenv("RATE_LIMIT_WINDOW_SEC", "60"))

monitor: DualMaintenanceMonitor | None = None
cached_threshold: float = DEFAULT_THRESHOLD
_rate_limit_lock = threading.Lock()
_rate_limit_hits: dict[str, deque[float]] = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    global monitor, cached_threshold
    monitor = DualMaintenanceMonitor()
    cached_threshold = _load_threshold()
    logger.info("Models loaded successfully (threshold=%.2f)", cached_threshold)
    yield


app = FastAPI(
    title="Predictive Maintenance Inference API",
    version="1.0.0",
    docs_url=None if IS_PROD else "/docs",
    redoc_url=None if IS_PROD else "/redoc",
    openapi_url=None if IS_PROD else "/openapi.json",
    lifespan=lifespan,
)


class TelemetryRequest(BaseModel):
    machine_id: str = Field(..., pattern=r"^[A-Za-z0-9_-]{1,32}$")
    timestamp: str = Field(default="N/A", max_length=64)
    model_type: Literal["xgboost", "lstm", "both"] = Field(default="both")
    features: dict[str, float] = Field(..., description="Telemetry and engineered feature values")

    @field_validator("features")
    @classmethod
    def validate_features(cls, v: dict[str, float]) -> dict[str, float]:
        if not v or len(v) > 64:
            raise ValueError("features must contain between 1 and 64 numeric entries")
        for k, val in v.items():
            if len(k) > 100 or not math.isfinite(val):
                raise ValueError(f"invalid feature key or non-finite value for '{k[:32]}'")
        return v

def _load_threshold() -> float:
    if monitor is not None and hasattr(monitor, "threshold"):
        try:
            return float(getattr(monitor, "threshold"))
        except (TypeError, ValueError):
            pass
    if os.path.exists(ALERT_CONFIG_PATH):
        try:
            with open(ALERT_CONFIG_PATH, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            for key in ("optimal_threshold", "threshold", "alert_threshold", "xgb_threshold"):
                if key in cfg:
                    return float(cfg[key])
        except Exception:
            pass
    return DEFAULT_THRESHOLD


def _build_alert_message(
    machine_id: str,
    model_type: str,
    result: dict[str, Any],
    threshold: float,
    seq_len: int = DEFAULT_SEQ_LEN,
    horizon: str = "next 24 hours",
) -> str:
    xgb_raw = result.get("xgboost")
    lstm_raw = result.get("lstm")

    xgb_prob: float | None = None
    if isinstance(xgb_raw, dict):
        val = xgb_raw.get("failure_probability", xgb_raw.get("probability", xgb_raw.get("score")))
        xgb_prob = float(val) if val is not None else None
    elif isinstance(xgb_raw, (int, float)):
        xgb_prob = float(xgb_raw)

    lstm_prob: float | None = None
    lstm_status: str | None = None
    buffer_len: int | None = None
    if isinstance(lstm_raw, dict):
        val = lstm_raw.get("failure_probability", lstm_raw.get("probability", lstm_raw.get("score")))
        lstm_prob = float(val) if val is not None else None
        lstm_status = lstm_raw.get("status")
        buffer_len = lstm_raw.get("buffered_steps", lstm_raw.get("buffer_size", lstm_raw.get("buffer_len")))
    elif isinstance(lstm_raw, (int, float)):
        lstm_prob = float(lstm_raw)

    if buffer_len is None:
        for k in ("buffered_steps", "buffer_size", "lstm_buffer_size", "buffer_length", "sequence_count"):
            if result.get(k) is not None:
                buffer_len = int(result[k])
                break

    xgb_hit = xgb_prob is not None and xgb_prob >= threshold
    lstm_hit = lstm_prob is not None and lstm_prob >= threshold
    probs = [p for p in (xgb_prob, lstm_prob) if p is not None]
    risk_prob = max(probs) if probs else None

    lstm_enabled = model_type in ("both", "lstm")
    lstm_warming = lstm_enabled and (
        lstm_prob is None
        or lstm_status == "WARMING_UP"
        or (buffer_len is not None and buffer_len < seq_len)
    )
    buf_text = f"{buffer_len}/{seq_len}" if buffer_len is not None else f"?/{seq_len}"

    if xgb_hit and lstm_hit and risk_prob is not None:
        return (
            f"Critical Warning: {risk_prob:.0%} probability of failure in {horizon} "
            f"for {machine_id}. Immediate maintenance recommended before breakdown."
        )

    if (xgb_hit or lstm_hit) and risk_prob is not None:
        if lstm_warming:
            return (
                f"Warning: {risk_prob:.0%} probability of failure in {horizon} "
                f"for {machine_id}. Schedule maintenance before breakdown "
                f"(LSTM warming up: {buf_text} steps)."
            )
        return (
            f"Warning: {risk_prob:.0%} probability of failure in {horizon} "
            f"for {machine_id}. Schedule maintenance before breakdown."
        )

    if lstm_warming:
        if risk_prob is not None:
            return (
                f"Normal: {risk_prob:.0%} probability of failure in {horizon} "
                f"for {machine_id}. LSTM warming up ({buf_text} steps)."
            )
        return (
            f"Warming Up for {machine_id}: Collecting sensor history ({buf_text} steps) "
            f"to estimate failure risk in {horizon}."
        )

    if risk_prob is not None:
        return (
            f"Normal: {risk_prob:.0%} probability of failure in {horizon} "
            f"for {machine_id}. Machine operating safely."
        )

    return f"Normal for {machine_id}: No failure risk detected for {horizon}."

def _check_rate_limit(request: Request) -> None:
    now = time.monotonic()
    client_ip = request.client.host if request.client else "unknown"
    with _rate_limit_lock:
        if len(_rate_limit_hits) > 1000:
            stale_ips = [
                ip
                for ip, ts in _rate_limit_hits.items()
                if not ts or now - ts[-1] > RATE_LIMIT_WINDOW_SEC
            ]
            for ip in stale_ips:
                del _rate_limit_hits[ip]

        timestamps = _rate_limit_hits.setdefault(client_ip, deque())
        while timestamps and now - timestamps[0] > RATE_LIMIT_WINDOW_SEC:
            timestamps.popleft()
        if len(timestamps) >= RATE_LIMIT_MAX_REQ:
            logger.warning("Rate limit exceeded for ip=%s", client_ip)
            raise HTTPException(status_code=429, detail="Too many requests. Please slow down.")
        timestamps.append(now)


@app.get("/health")
def health_check() -> JSONResponse:
    if monitor is None:
        return JSONResponse(
            status_code=503,
            content={"status": "unavailable", "models_loaded": "false"},
        )
    return JSONResponse(
        status_code=200,
        content={"status": "ok", "models_loaded": "true"},
    )

@app.post("/predict")
def predict_failure(payload: TelemetryRequest, request: Request) -> dict[str, Any]:
    _check_rate_limit(request)

    if monitor is None:
        raise HTTPException(status_code=503, detail="Models are not initialized")

    row_dict = {
        **payload.features,
        "machine_id": payload.machine_id,
        "timestamp": payload.timestamp,
    }

    try:
        result = monitor.predict(row_dict=row_dict, model_type=payload.model_type)
        if isinstance(result, dict):
            seq_len = int(getattr(monitor, "seq_len", DEFAULT_SEQ_LEN))
            result.setdefault(
                "alert_message",
                _build_alert_message(
                    machine_id=payload.machine_id,
                    model_type=payload.model_type,
                    result=result,
                    threshold=cached_threshold,
                    seq_len=seq_len,
                ),
            )
        return result
    except KeyError as exc:
        logger.warning("Missing required feature column for machine_id=%s: %s", payload.machine_id, exc)
        raise HTTPException(status_code=422, detail="Missing required feature column") from exc
    except Exception:
        logger.exception("Inference failed for machine_id=%s", payload.machine_id)
        raise HTTPException(status_code=500, detail="Internal inference error")