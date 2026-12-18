import json
import os
from typing import Any, Literal
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from modeling.predict import DualMaintenanceMonitor

ALERT_CONFIG_PATH = os.getenv("ALERT_CONFIG_PATH", "models/alert_config.json")
DEFAULT_THRESHOLD = 0.89
DEFAULT_SEQ_LEN = 24

app = FastAPI(title="Predictive Maintenance Inference API", version="1.0.0")
monitor: DualMaintenanceMonitor | None = None


class TelemetryRequest(BaseModel):
    machine_id: str = Field(..., min_length=1)
    timestamp: str = Field(default="N/A")
    model_type: Literal["xgboost", "lstm", "both"] = Field(default="both")
    features: dict[str, Any] = Field(..., description="Telemetry and engineered feature values")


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
            for key in ("threshold", "alert_threshold", "xgb_threshold"):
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

    # Strictly compare probabilities against the threshold (0.89)
    xgb_hit = xgb_prob is not None and xgb_prob >= threshold
    lstm_hit = lstm_prob is not None and lstm_prob >= threshold

    lstm_enabled = model_type in ("both", "lstm")
    lstm_warming = lstm_enabled and (
        lstm_prob is None
        or lstm_status == "WARMING_UP"
        or (buffer_len is not None and buffer_len < seq_len)
    )
    buf_text = f"{buffer_len}/{seq_len}" if buffer_len is not None else f"?/{seq_len}"

    if xgb_hit and lstm_hit:
        return (
            f"CRITICAL ALERT for {machine_id}: Both XGBoost ({xgb_prob:.2%}) and LSTM ({lstm_prob:.2%}) "
            f"exceeded the {threshold:.2f} failure threshold. Immediate inspection recommended."
        )

    if xgb_hit:
        if not lstm_enabled:
            return (
                f"WARNING for {machine_id}: XGBoost exceeded the {threshold:.2f} threshold ({xgb_prob:.2%}). "
                f"LSTM was not run."
            )
        if lstm_warming:
            return (
                f"WARNING for {machine_id}: XGBoost exceeded the {threshold:.2f} threshold ({xgb_prob:.2%}). "
                f"LSTM buffer is still warming up ({buf_text} steps)."
            )
        return (
            f"WARNING for {machine_id}: XGBoost exceeded the {threshold:.2f} threshold ({xgb_prob:.2%}), "
            f"while LSTM is below threshold ({lstm_prob:.2%})."
        )

    if lstm_hit:
        if xgb_prob is not None:
            return (
                f"WARNING for {machine_id}: LSTM exceeded the {threshold:.2f} threshold ({lstm_prob:.2%}), "
                f"while XGBoost is below threshold ({xgb_prob:.2%})."
            )
        return (
            f"WARNING for {machine_id}: LSTM exceeded the {threshold:.2f} threshold ({lstm_prob:.2%}). "
            f"XGBoost was not run."
        )

    if lstm_warming:
        xgb_note = f"XGBoost is below threshold ({xgb_prob:.2%}). " if xgb_prob is not None else ""
        return (
            f"NORMAL (Warming Up) for {machine_id}: {xgb_note}"
            f"LSTM buffer at {buf_text} steps (requires {seq_len} steps)."
        )

    if model_type == "xgboost" and xgb_prob is not None:
        return f"NORMAL for {machine_id}: XGBoost ({xgb_prob:.2%}) is below the {threshold:.2f} threshold."

    if model_type == "lstm" and lstm_prob is not None:
        return f"NORMAL for {machine_id}: LSTM ({lstm_prob:.2%}) is below the {threshold:.2f} threshold."

    return (
        f"NORMAL for {machine_id}: Both XGBoost ({xgb_prob:.2%}) and LSTM ({lstm_prob:.2%}) "
        f"are below the {threshold:.2f} threshold."
    )

@app.on_event("startup")
def load_models() -> None:
    global monitor
    monitor = DualMaintenanceMonitor()


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok", "models_loaded": str(monitor is not None).lower()}


@app.post("/predict")
def predict_failure(payload: TelemetryRequest) -> dict[str, Any]:
    if monitor is None:
        raise HTTPException(status_code=503, detail="Models are not initialized")

    row_dict = {
        "machine_id": payload.machine_id,
        "timestamp": payload.timestamp,
        **payload.features,
    }

    try:
        result = monitor.predict(row_dict=row_dict, model_type=payload.model_type)
        if isinstance(result, dict):
            threshold = _load_threshold()
            seq_len = int(getattr(monitor, "seq_len", DEFAULT_SEQ_LEN))
            result.setdefault(
                "alert_message",
                _build_alert_message(
                    machine_id=payload.machine_id,
                    model_type=payload.model_type,
                    result=result,
                    threshold=threshold,
                    seq_len=seq_len,
                ),
            )
        return result
    except KeyError as exc:
        raise HTTPException(status_code=422, detail=f"Missing required feature column: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc