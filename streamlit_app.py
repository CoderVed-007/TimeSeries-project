import json
import math
import os
import re
import threading
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import csv
import time
from collections import deque

MAX_CSV_COLS = 100
MAX_JSON_CHARS = 12_000
MAX_PREDICTIONS_PER_MIN = 150
FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r", "\n")

try:
    import joblib
except ImportError:
    joblib = None

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
RUN_MODE = os.getenv("RUN_MODE", "standalone").lower()
API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
ALERT_CONFIG_PATH = os.getenv("ALERT_CONFIG_PATH", "models/alert_config.json")
PREPROCESSOR_PATH = os.getenv("PREPROCESSOR_PATH", "models/preprocessor.joblib")
DEFAULT_THRESHOLD = 0.89
NUM_FEATURES = 47
LSTM_SEQ_LEN = 24
MAX_CSV_BYTES = 5 * 1024 * 1024  # 5 MB
MAX_CSV_ROWS = 100
MAX_HISTORY = 500
MACHINE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")

st.set_page_config(
    page_title="Predictive Maintenance Monitor",
    page_icon="⚙️",
    layout="wide",
)
st.markdown(
    """
    <style>
        /* Let the top bar scroll away with the page instead of slicing the title */
        header[data-testid="stHeader"] {
            position: absolute;
            background: transparent;
        }
        /* Hide the unused Streamlit Deploy button */
        [data-testid="stAppDeployButton"] {
            display: none;
        }
        /* Move the dashboard title cleanly higher without clipping */
        .block-container,
        [data-testid="stMainBlockContainer"] {
            padding-top: 2rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Helpers: Local Metadata, Standalone Inference & API Calls
# ---------------------------------------------------------------------------
@st.cache_resource
def load_alert_threshold() -> float:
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


def _extract_names_from_obj(obj: Any) -> list[str] | None:
    if hasattr(obj, "feature_names_in_"):
        return [str(c) for c in obj.feature_names_in_]
    if hasattr(obj, "steps"):  # sklearn Pipeline
        for _, step in obj.steps:
            names = _extract_names_from_obj(step)
            if names:
                return names
    if isinstance(obj, dict):
        for key in ("feature_names", "features", "columns", "feature_cols"):
            if key in obj and isinstance(obj[key], (list, tuple)):
                return [str(c) for c in obj[key]]
        for val in obj.values():
            names = _extract_names_from_obj(val)
            if names:
                return names
    return None


@st.cache_resource
def load_feature_names() -> list[str]:
    if joblib is not None and os.path.exists(PREPROCESSOR_PATH):
        try:
            prep = joblib.load(PREPROCESSOR_PATH)
            names = _extract_names_from_obj(prep)
            if names and len(names) == NUM_FEATURES:
                return names
            if names:
                return names
        except Exception:
            pass
    return [f"feature_{i}" for i in range(NUM_FEATURES)]


@st.cache_resource
def get_http_session() -> requests.Session:
    return requests.Session()


@st.cache_resource
def load_local_monitor():
    from modeling.predict import DualMaintenanceMonitor

    return DualMaintenanceMonitor(), threading.Lock()


def check_backend_health(api_url: str) -> tuple[bool, dict[str, Any]]:
    if RUN_MODE == "standalone":
        try:
            load_local_monitor()
            return True, {
                "status": "ok",
                "mode": "standalone-in-process",
                "models_loaded": True,
            }
        except Exception as exc:
            return False, {"error": f"Local model load failed: {type(exc).__name__}"}

    try:
        resp = get_http_session().get(f"{api_url}/health", timeout=3)
        resp.raise_for_status()
        return True, resp.json()
    except Exception:
        return False, {"error": "Backend service is currently unreachable."}


def build_payload(
    machine_id: str,
    timestamp: str,
    model_type: str,
    features: dict[str, float],
) -> dict[str, Any]:
    return {
        "machine_id": machine_id,
        "timestamp": timestamp,
        "model_type": model_type,
        "features": features,
    }

   
@st.cache_resource
def get_global_rate_limiter():
    return deque(), threading.Lock()

def check_global_rate_limit(cost: int = 1, max_per_min: int = 300) -> None:
    now = time.monotonic()
    hits, rl_lock = get_global_rate_limiter()
    with rl_lock:
        while hits and now - hits[0] > 60.0:
            hits.popleft()
        if len(hits) + cost > max_per_min:
            raise RuntimeError("Server busy (rate limit reached). Please wait a moment.")
        hits.extend([now] * cost)


def call_predict(api_url: str, payload: dict[str, Any]) -> dict[str, Any]:
    if RUN_MODE == "standalone":
        monitor, lock = load_local_monitor()
        scoped_machine_id = f"{st.session_state.session_key}_{payload['machine_id']}"
        row_dict = {
            **payload["features"],
            "machine_id": scoped_machine_id,
            "timestamp": payload["timestamp"],
        }
        with lock:
            result = monitor.predict(
                row_dict=row_dict,
                model_type=payload["model_type"],
            )
        if isinstance(result, dict):
            result = dict(result)
            if "machine_id" in result:
                result["machine_id"] = payload["machine_id"]
        return result

    resp = get_http_session().post(f"{api_url}/predict", json=payload, timeout=10)
    resp.raise_for_status()
    return resp.json()


def parse_prediction_response(resp: dict[str, Any], threshold: float) -> dict[str, Any]:
    """Normalize common flat or nested DualMaintenanceMonitor schemas."""
    xgb_prob = None
    lstm_prob = None
    buffer_len = None
    lstm_ready = None
    alert = None

    if isinstance(resp.get("xgboost"), dict):
        xgb_dict = resp["xgboost"]
        xgb_prob = xgb_dict.get(
            "failure_probability",
            xgb_dict.get("probability", xgb_dict.get("score")),
        )
        if xgb_dict.get("status") not in (None, "NORMAL", "WARMING_UP"):
            alert = True
    elif isinstance(resp.get("xgboost"), (int, float)):
        xgb_prob = float(resp["xgboost"])

    if isinstance(resp.get("lstm"), dict):
        lstm_dict = resp["lstm"]
        lstm_prob = lstm_dict.get(
            "failure_probability",
            lstm_dict.get("probability", lstm_dict.get("score")),
        )
        buffer_len = lstm_dict.get(
            "buffered_steps",
            lstm_dict.get("buffer_size", lstm_dict.get("buffer_len")),
        )
        lstm_ready = lstm_dict.get("ready")
        if lstm_ready is None and "status" in lstm_dict:
            lstm_ready = lstm_dict["status"] != "WARMING_UP"
        if lstm_dict.get("status") not in (None, "NORMAL", "WARMING_UP"):
            alert = True
    elif isinstance(resp.get("lstm"), (int, float)):
        lstm_prob = float(resp["lstm"])

    preds = resp.get("predictions")
    if isinstance(preds, dict):
        xgb_prob = xgb_prob if xgb_prob is not None else preds.get("xgboost")
        lstm_prob = lstm_prob if lstm_prob is not None else preds.get("lstm")

    for k in ("xgboost_probability", "xgb_probability", "xgb_prob", "xgboost_prob", "xgb_score"):
        if xgb_prob is None and resp.get(k) is not None:
            xgb_prob = float(resp[k])

    for k in ("lstm_probability", "lstm_prob", "lstm_score"):
        if lstm_prob is None and resp.get(k) is not None:
            lstm_prob = float(resp[k])

    for k in ("buffered_steps", "buffer_size", "lstm_buffer_size", "buffer_length", "sequence_count"):
        if buffer_len is None and resp.get(k) is not None:
            buffer_len = int(resp[k])

    for k in ("lstm_ready", "buffer_ready"):
        if lstm_ready is None and resp.get(k) is not None:
            lstm_ready = bool(resp[k])

    for k in ("alert", "is_alert", "anomaly", "failure_alert"):
        if alert is None and resp.get(k) is not None:
            alert = bool(resp[k])

    if alert is None:
        probs = [p for p in (xgb_prob, lstm_prob) if p is not None]
        alert = any(p >= threshold for p in probs) if probs else False

    return {
        "xgb_prob": xgb_prob,
        "lstm_prob": lstm_prob,
        "buffer_len": buffer_len,
        "lstm_ready": lstm_ready,
        "alert": alert,
    }


def build_alert_message(
    machine_id: str,
    model_type: str,
    xgb_prob: float | None,
    lstm_prob: float | None,
    buffer_len: int | None,
    lstm_ready: bool | None,
    alert: bool,
    threshold: float = DEFAULT_THRESHOLD,
    seq_len: int = LSTM_SEQ_LEN,
    api_alert_message: str | None = None,
    horizon: str = "next 24 hours",
) -> tuple[str, str]:
    xgb_prob = float(xgb_prob) if xgb_prob is not None else None
    lstm_prob = float(lstm_prob) if lstm_prob is not None else None

    xgb_hit = xgb_prob is not None and xgb_prob >= threshold
    lstm_hit = lstm_prob is not None and lstm_prob >= threshold
    probs = [p for p in (xgb_prob, lstm_prob) if p is not None]
    risk_prob = max(probs) if probs else None

    lstm_enabled = model_type in ("both", "lstm")
    lstm_warming = lstm_enabled and (
        lstm_prob is None
        or lstm_ready is False
        or (buffer_len is not None and buffer_len < seq_len)
    )
    buf_text = f"{buffer_len}/{seq_len}" if buffer_len is not None else f"?/{seq_len}"

    if xgb_hit and lstm_hit:
        severity = "critical"
    elif xgb_hit or lstm_hit:
        severity = "warning"
    elif lstm_warming:
        severity = "info"
    else:
        severity = "normal"

    if api_alert_message:
        return severity, api_alert_message

    if xgb_hit and lstm_hit and risk_prob is not None:
        return (
            "critical",
            f"Critical Warning: {risk_prob:.0%} probability of failure in {horizon} "
            f"for {machine_id}. Immediate maintenance recommended before breakdown.",
        )

    if (xgb_hit or lstm_hit) and risk_prob is not None:
        if lstm_warming:
            return (
                "warning",
                f"Warning: {risk_prob:.0%} probability of failure in {horizon} "
                f"for {machine_id}. Schedule maintenance before breakdown "
                f"(LSTM warming up: {buf_text} steps).",
            )
        return (
            "warning",
            f"Warning: {risk_prob:.0%} probability of failure in {horizon} "
            f"for {machine_id}. Schedule maintenance before breakdown.",
        )

    if lstm_warming:
        if risk_prob is not None:
            return (
                "info",
                f"Normal: {risk_prob:.0%} probability of failure in {horizon} "
                f"for {machine_id}. LSTM warming up ({buf_text} steps).",
            )
        return (
            "info",
            f"Warming Up for {machine_id}: Collecting sensor history ({buf_text} steps) "
            f"to estimate failure risk in {horizon}.",
        )

    if risk_prob is not None:
        return (
            "normal",
            f"Normal: {risk_prob:.0%} probability of failure in {horizon} "
            f"for {machine_id}. Machine operating safely.",
        )

    return "normal", f"Normal for {machine_id}: No failure risk detected for {horizon}."


def record_prediction(
    machine_id: str,
    timestamp: str,
    model_type: str,
    raw_resp: dict[str, Any],
    threshold: float,
) -> dict[str, Any]:
    parsed = parse_prediction_response(raw_resp, threshold)
    entry = {
        "machine_id": machine_id,
        "timestamp": timestamp,
        "model_type": model_type,
        **parsed,
        "raw": raw_resp,
    }
    st.session_state.history.append(entry)
    if len(st.session_state.history) > MAX_HISTORY:
        st.session_state.history = st.session_state.history[-MAX_HISTORY:]
    return entry


if "history" not in st.session_state:
    st.session_state.history = []
if "default_machine_id" not in st.session_state:
    st.session_state.default_machine_id = f"machine_{uuid.uuid4().hex[:6]}"
if "session_key" not in st.session_state:
    st.session_state.session_key = uuid.uuid4().hex[:8]

feature_names = load_feature_names()
threshold = load_alert_threshold()


# ---------------------------------------------------------------------------
# Sidebar: Connection & Request Settings
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Inference Engine")
    healthy, health_info = check_backend_health(API_URL)
    if healthy:
        status_label = "Engine Online (Standalone)" if RUN_MODE == "standalone" else "API Online"
        st.success(status_label)
        with st.expander("Health Payload", expanded=False):
            st.json(health_info)
    else:
        st.error("Inference Engine Unavailable")
        st.caption(health_info.get("error", "Backend service is currently unreachable."))

    st.divider()
    st.header("Inference Parameters")
    raw_machine_id = st.text_input(
        "Machine ID",
        value=st.session_state.default_machine_id,
        max_chars=32,
        help="1-32 characters: letters, numbers, underscores, or hyphens.",
    ).strip()
    if MACHINE_ID_RE.match(raw_machine_id):
        machine_id = raw_machine_id
    else:
        st.warning("Machine ID must be 1-32 letters, numbers, '_' or '-'. Using session default.")
        machine_id = st.session_state.default_machine_id

    model_type = st.selectbox(
        "Model Type",
        options=["both", "xgboost", "lstm"],
        index=0,
        help="LSTM requires a 24-step buffer per machine before producing scores.",
    )
    use_current_time = st.checkbox("Use Current UTC Timestamp", value=True)
    if use_current_time:
        timestamp_str = datetime.now(timezone.utc).isoformat()
    else:
        timestamp_str = st.text_input(
            "Timestamp (ISO-8601)",
            value=datetime.now(timezone.utc).isoformat(),
            max_chars=64,
        )

    st.metric("Alert Threshold", f"{threshold:.2f}")
    if st.button("Clear Prediction History", use_container_width=True):
        st.session_state.history = []
        st.session_state.session_key = uuid.uuid4().hex[:8]
        st.rerun()


# ---------------------------------------------------------------------------
# Main Header, Latest Metrics & Direct Alert Message Section
# ---------------------------------------------------------------------------
st.title("Dual-Model Predictive Maintenance Dashboard")
st.caption(
    "Real-time XGBoost (pointwise) + PyTorch LSTM (24-step sequence buffer) monitoring"
)

machine_history = [h for h in st.session_state.history if h["machine_id"] == machine_id]
if machine_history:
    latest = machine_history[-1]
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        xgb_val = f"{latest['xgb_prob']:.4f}" if latest["xgb_prob"] is not None else "N/A"
        st.metric("XGBoost Failure Prob", xgb_val)
    with c2:
        lstm_val = f"{latest['lstm_prob']:.4f}" if latest["lstm_prob"] is not None else "Warming up"
        st.metric("LSTM Failure Prob", lstm_val)
    with c3:
        buf_val = (
            f"{latest['buffer_len']} / {LSTM_SEQ_LEN}"
            if latest["buffer_len"] is not None
            else f"{min(len(machine_history), LSTM_SEQ_LEN)} / {LSTM_SEQ_LEN} (est.)"
        )
        st.metric("LSTM Buffer Steps", buf_val)
    with c4:
        if latest["alert"]:
            st.error(f"ALERT (>= {threshold:.2f})")
        else:
            st.success(f"NORMAL (< {threshold:.2f})")

    st.subheader("System Prediction")
    effective_buf_len = (
        latest["buffer_len"]
        if latest["buffer_len"] is not None
        else min(len(machine_history), LSTM_SEQ_LEN)
    )
    severity, alert_msg = build_alert_message(
        machine_id=machine_id,
        model_type=latest.get("model_type", model_type),
        xgb_prob=latest.get("xgb_prob"),
        lstm_prob=latest.get("lstm_prob"),
        buffer_len=effective_buf_len,
        lstm_ready=latest.get("lstm_ready"),
        alert=bool(latest.get("alert")),
        threshold=threshold,
        seq_len=LSTM_SEQ_LEN,
        api_alert_message=latest.get("raw", {}).get("alert_message"),
    )
    if severity == "critical":
        st.error(f"🚨 **{alert_msg}**")
    elif severity == "warning":
        st.warning(f"⚠️ **{alert_msg}**")
    elif severity == "info":
        st.info(f"⏳ **{alert_msg}**")
    else:
        st.success(f"✅ **{alert_msg}**")
else:
    st.subheader("System Prediction")
    st.info(
        f"Awaiting telemetry for `{machine_id}`. Submit a prediction or run the 24-step simulator below."
    )


# ---------------------------------------------------------------------------
# Input Tabs
# ---------------------------------------------------------------------------
tab_single, tab_sim, tab_csv = st.tabs(
    ["Single Prediction", "24-Step Stream Simulator", "CSV Batch Replay"]
)

with tab_single:
    st.subheader(f"Submit 47-Feature Reading for `{machine_id}`")
    input_mode = st.radio(
        "Input Mode",
        ["Feature Table Editor", "Raw JSON Dict"],
        horizontal=True,
    )

    features_dict: dict[str, float] | None = None

    if input_mode == "Feature Table Editor":
        default_df = pd.DataFrame(
            {"feature": feature_names, "value": [0.0] * len(feature_names)}
        )
        edited_df = st.data_editor(
            default_df,
            use_container_width=True,
            height=340,
            disabled=["feature"],
            key="single_feature_editor",
        )
        features_dict = {
            row["feature"]: float(row["value"]) for _, row in edited_df.iterrows()
        }
    else:
        sample_json = json.dumps({name: 0.0 for name in feature_names}, indent=2)
        json_text = st.text_area(
            "47-Feature JSON",
            value=sample_json,
            height=320,
            max_chars=MAX_JSON_CHARS,
        )
        try:
            parsed_json = json.loads(json_text)
            if isinstance(parsed_json, dict):
                features_dict = {str(k): float(v) for k, v in parsed_json.items()}
            else:
                st.warning("JSON must be an object mapping feature names to numeric values.")
        except Exception:
            st.warning("Invalid JSON. Please provide a valid JSON object of numeric values.")

    if features_dict is not None and (
        not features_dict
        or len(features_dict) > 64
        or any(len(k) > 100 or not math.isfinite(v) and abs(v) <= 1e15 for k, v in features_dict.items())
    ):
        st.warning("Provide 1 to 64 finite numeric values (feature names max 100 chars, no NaN/Infinity).")
        features_dict = None
    if st.button("Run Prediction", type="primary", disabled=not healthy or features_dict is None):
        payload = build_payload(machine_id, timestamp_str, model_type, features_dict)
        try:
            raw_resp = call_predict(API_URL, payload)
            entry = record_prediction(machine_id, timestamp_str, model_type, raw_resp, threshold)
            st.success("Prediction received.")
            with st.expander("Latest Prediction Response", expanded=True):
                st.json(entry["raw"])
            st.rerun()
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "unknown"
            if status == 429:
                st.error("Too many requests. Please wait a moment and try again.")
            elif status == 422:
                st.error("Invalid input values. Please check your feature data and try again.")
            else:
                st.error(f"Prediction service returned an error (HTTP {status}).")
        except KeyError:
            st.error("Missing one or more required feature columns.")
        except Exception:
            st.error("Prediction failed. Please check your input values and try again.")

with tab_sim:
    st.subheader("Simulate Sequential Readings (Fill 24-Step LSTM Buffer)")
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        n_steps = st.number_input("Number of Steps", min_value=1, max_value=100, value=24)
    with col_b:
        base_mean = st.number_input("Baseline Mean", value=0.0, step=0.5)
    with col_c:
        drift_slope = st.number_input("Per-Step Drift", value=0.05, step=0.05)

    noise_std = st.slider("Gaussian Noise Std", min_value=0.0, max_value=2.0, value=0.25, step=0.05)

    if st.button("Send Simulated Stream", type="primary", disabled=not healthy):
        progress = st.progress(0)
        start_ts = datetime.now(timezone.utc) - timedelta(minutes=int(n_steps))
        errors = 0

        for i in range(int(n_steps)):
            ts = (start_ts + timedelta(minutes=i + 1)).isoformat()
            vals = np.random.normal(loc=base_mean + i * drift_slope, scale=noise_std, size=len(feature_names))
            sim_features = {name: float(round(val, 5)) for name, val in zip(feature_names, vals)}
            payload = build_payload(machine_id, ts, model_type, sim_features)
            try:
                raw_resp = call_predict(API_URL, payload)
                record_prediction(machine_id, ts, model_type, raw_resp, threshold)
            except requests.HTTPError as exc:
                errors += 1
                status = exc.response.status_code if exc.response is not None else "unknown"
                if status == 429:
                    st.error(f"Step {i + 1} stopped: rate limit reached. Please wait a minute.")
                else:
                    st.error(f"Step {i + 1} failed (HTTP {status}).")
                break
            except Exception:
                errors += 1
                st.error(f"Step {i + 1} failed during prediction.")
                break
            progress.progress((i + 1) / int(n_steps))

        if errors == 0:
            st.success(f"Completed {n_steps} sequential predictions for `{machine_id}`.")
            st.rerun()

with tab_csv:
    st.subheader("Upload CSV for Sequential Replay")
    st.caption(
        f"CSV should contain the {NUM_FEATURES} feature columns (max 5 MB, up to {MAX_CSV_ROWS} rows replayed)."
    )
    uploaded = st.file_uploader("Choose a CSV file", type=["csv"])
    if uploaded is not None:
        if uploaded.size > MAX_CSV_BYTES:
            st.error("File is too large. Maximum allowed CSV size is 5 MB.")
        else:
            try:
                first_line = uploaded.getvalue().split(b"\n", 1)[0]
                if not first_line or len(first_line) > 32_768:
                    st.error("CSV header is empty or exceeds the maximum safe line length.")
                    df_csv = None
                else:
                    header_cols = next(csv.reader([first_line.decode("utf-8", errors="replace")]), [])
                    if len(header_cols) > MAX_CSV_COLS:
                        st.error(f"CSV has too many columns ({len(header_cols)} found; max {MAX_CSV_COLS}).")
                        df_csv = None
                    else:
                        uploaded.seek(0)
                        df_csv = pd.read_csv(uploaded, nrows=MAX_CSV_ROWS)
                
            except Exception:
                st.error("Could not read CSV file. Please upload a valid UTF-8 CSV.")
                df_csv = None

            if df_csv is not None:
                if df_csv.empty:
                    st.warning("Uploaded CSV has no data rows.")
                else:
                    st.dataframe(df_csv.head(10), use_container_width=True)

                    missing = [c for c in feature_names if c not in df_csv.columns]
                    numeric_cols = df_csv.select_dtypes(include=[np.number]).columns.tolist()

                    if missing:
                        st.warning(
                            f"Missing {len(missing)} expected feature columns (e.g., {missing[:5]}). "
                            f"If your CSV has {NUM_FEATURES} numeric columns in order, you can map them by position."
                        )
                        use_positional = st.checkbox(
                            f"Map first {NUM_FEATURES} numeric columns by position",
                            value=False,
                        )
                    else:
                        use_positional = False

                    positional_invalid = use_positional and len(numeric_cols) < len(feature_names)
                    if positional_invalid:
                        st.warning(
                            f"Need at least {len(feature_names)} numeric columns for positional mapping, found {len(numeric_cols)}."
                        )

                    max_rows = st.number_input(
                        "Rows to replay",
                        min_value=1,
                        max_value=min(len(df_csv), MAX_CSV_ROWS),
                        value=min(len(df_csv), 50),
                    )

                    replay_disabled = (
                        not healthy
                        or (bool(missing) and not use_positional)
                        or positional_invalid
                    )

                    if st.button("Replay CSV Rows", type="primary", disabled=replay_disabled):
                        progress = st.progress(0)
                        had_error = False

                        for idx in range(int(max_rows)):
                            row = df_csv.iloc[idx]
                            row_mid = (
                                str(row["machine_id"]).strip()
                                if "machine_id" in df_csv.columns and pd.notna(row["machine_id"])
                                else machine_id
                            )
                            row_ts = (
                                str(row["timestamp"]).strip()
                                if "timestamp" in df_csv.columns and pd.notna(row["timestamp"])
                                else datetime.now(timezone.utc).isoformat()
                            )
                            if not MACHINE_ID_RE.match(row_mid):
                                st.error(f"Row {idx + 1} has an invalid machine_id (letters, numbers, '_' or '-', max 32 chars). Replay stopped.")
                                had_error = True
                                break
                            if len(row_ts) > 64 or row_ts[:1] in FORMULA_PREFIXES:
                                st.error(f"Row {idx + 1} has an invalid or unsafe timestamp. Replay stopped.")
                                had_error = True
                                break
                            try:
                                if use_positional:
                                    row_features = {
                                        fname: float(row[col])
                                        for fname, col in zip(feature_names, numeric_cols[: len(feature_names)])
                                    }
                                else:
                                    row_features = {fname: float(row[fname]) for fname in feature_names}
                            except (TypeError, ValueError):
                                st.error(f"Row {idx + 1} contains non-numeric feature values. Replay stopped.")
                                had_error = True
                                break

                            if any(not math.isfinite(v) and abs(v) <= 1e15 for v in row_features.values()):
                                st.error(f"Row {idx + 1} contains missing or non-finite values. Replay stopped.")
                                had_error = True
                                break

                            payload = build_payload(row_mid, row_ts, model_type, row_features)
                            try:
                                raw_resp = call_predict(API_URL, payload)
                                record_prediction(row_mid, row_ts, model_type, raw_resp, threshold)
                            except Exception:
                                st.error(f"Row {idx + 1} failed during prediction. Replay stopped.")
                                had_error = True
                                break
                            progress.progress((idx + 1) / int(max_rows))

                        if not had_error:
                            st.rerun()


# ---------------------------------------------------------------------------
# Prediction History Visualization
# ---------------------------------------------------------------------------
st.divider()
st.subheader(f"Prediction Timeline — `{machine_id}`")

if machine_history:
    hist_df = pd.DataFrame(
        [
            {
                "step": idx + 1,
                "timestamp": h["timestamp"],
                "xgboost_prob": h["xgb_prob"],
                "lstm_prob": h["lstm_prob"],
                "buffer_len": h["buffer_len"],
                "alert": h["alert"],
            }
            for idx, h in enumerate(machine_history)
        ]
    )

    fig = go.Figure()
    if hist_df["xgboost_prob"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=hist_df["step"],
                y=hist_df["xgboost_prob"],
                mode="lines+markers",
                name="XGBoost",
            )
        )
    if hist_df["lstm_prob"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=hist_df["step"],
                y=hist_df["lstm_prob"],
                mode="lines+markers",
                name="LSTM (24-step)",
            )
        )
    fig.add_hline(
        y=threshold,
        line_dash="dash",
        line_color="red",
        annotation_text=f"Alert Threshold ({threshold:.2f})",
        annotation_position="top left",
    )
    fig.update_layout(
        xaxis_title="Prediction Step",
        yaxis_title="Failure Probability",
        yaxis_range=[0, 1.05],
        height=380,
        margin=dict(l=20, r=20, t=30, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(hist_df.iloc[::-1], use_container_width=True, height=260)
else:
    st.info("No predictions recorded yet for this machine. Submit a reading or run the simulator above.")