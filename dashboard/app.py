import json
import os
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

try:
    import joblib
except ImportError:
    joblib = None

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
ALERT_CONFIG_PATH = os.getenv("ALERT_CONFIG_PATH", "models/alert_config.json")
PREPROCESSOR_PATH = os.getenv("PREPROCESSOR_PATH", "models/preprocessor.joblib")
DEFAULT_THRESHOLD = 0.89
NUM_FEATURES = 47
LSTM_SEQ_LEN = 24

st.set_page_config(
    page_title="Predictive Maintenance Monitor",
    page_icon="⚙️",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Helpers: Local Metadata & API Calls
# ---------------------------------------------------------------------------
@st.cache_resource
def load_alert_threshold() -> float:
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


def check_backend_health(api_url: str) -> tuple[bool, dict[str, Any]]:
    try:
        resp = requests.get(f"{api_url}/health", timeout=3)
        resp.raise_for_status()
        return True, resp.json()
    except Exception as exc:
        return False, {"error": str(exc)}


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


def call_predict(api_url: str, payload: dict[str, Any]) -> dict[str, Any]:
    resp = requests.post(f"{api_url}/predict", json=payload, timeout=10)
    resp.raise_for_status()
    return resp.json()


def parse_prediction_response(resp: dict[str, Any], threshold: float) -> dict[str, Any]:
    """Normalize common flat or nested FastAPI DualMaintenanceMonitor schemas."""
    xgb_prob = None
    lstm_prob = None
    buffer_len = None
    lstm_ready = None
    alert = None

    # Nested dict format: {"xgboost": {"failure_probability": ...}, "lstm": {"failure_probability": ...}}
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

    # Nested predictions dict: {"predictions": {"xgboost": ..., "lstm": ...}}
    preds = resp.get("predictions")
    if isinstance(preds, dict):
        xgb_prob = xgb_prob if xgb_prob is not None else preds.get("xgboost")
        lstm_prob = lstm_prob if lstm_prob is not None else preds.get("lstm")

    # Flat keys fallback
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
) -> tuple[str, str]:
    """Build (severity, message) using probabilities, threshold (0.89), and 24-step buffer state."""
    xgb_prob = float(xgb_prob) if xgb_prob is not None else None
    lstm_prob = float(lstm_prob) if lstm_prob is not None else None

    xgb_hit = xgb_prob is not None and xgb_prob >= threshold
    lstm_hit = lstm_prob is not None and lstm_prob >= threshold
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

    if xgb_hit and lstm_hit:
        return (
            "critical",
            f"CRITICAL ALERT for {machine_id}: Both XGBoost ({xgb_prob:.2%}) and LSTM ({lstm_prob:.2%}) "
            f"exceeded the {threshold:.2f} failure threshold. Immediate inspection recommended.",
        )

    if xgb_hit:
        if not lstm_enabled:
            return (
                "warning",
                f"WARNING for {machine_id}: XGBoost exceeded the {threshold:.2f} threshold ({xgb_prob:.2%}). "
                f"LSTM was not run.",
            )
        if lstm_warming:
            return (
                "warning",
                f"WARNING for {machine_id}: XGBoost exceeded the {threshold:.2f} threshold ({xgb_prob:.2%}). "
                f"LSTM buffer is still warming up ({buf_text} steps).",
            )
        return (
            "warning",
            f"WARNING for {machine_id}: XGBoost exceeded the {threshold:.2f} threshold ({xgb_prob:.2%}), "
            f"while LSTM is below threshold ({lstm_prob:.2%}).",
        )

    if lstm_hit:
        if xgb_prob is not None:
            return (
                "warning",
                f"WARNING for {machine_id}: LSTM exceeded the {threshold:.2f} threshold ({lstm_prob:.2%}), "
                f"while XGBoost is below threshold ({xgb_prob:.2%}).",
            )
        return (
            "warning",
            f"WARNING for {machine_id}: LSTM exceeded the {threshold:.2f} threshold ({lstm_prob:.2%}). "
            f"XGBoost was not run.",
        )

    if lstm_warming:
        xgb_note = f"XGBoost is below threshold ({xgb_prob:.2%}). " if xgb_prob is not None else ""
        return (
            "info",
            f"NORMAL (Warming Up) for {machine_id}: {xgb_note}"
            f"LSTM buffer at {buf_text} steps (requires {seq_len} steps).",
        )

    if model_type == "xgboost" and xgb_prob is not None:
        return (
            "normal",
            f"NORMAL for {machine_id}: XGBoost ({xgb_prob:.2%}) is below the {threshold:.2f} threshold.",
        )

    if model_type == "lstm" and lstm_prob is not None:
        return (
            "normal",
            f"NORMAL for {machine_id}: LSTM ({lstm_prob:.2%}) is below the {threshold:.2f} threshold.",
        )

    return (
        "normal",
        f"NORMAL for {machine_id}: Both XGBoost ({xgb_prob:.2%}) and LSTM ({lstm_prob:.2%}) "
        f"are below the {threshold:.2f} threshold.",
    )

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
    return entry


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
if "history" not in st.session_state:
    st.session_state.history = []

feature_names = load_feature_names()
threshold = load_alert_threshold()


# ---------------------------------------------------------------------------
# Sidebar: Connection & Request Settings
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Backend Connection")
    st.caption(f"API URL: `{API_URL}`")
    healthy, health_info = check_backend_health(API_URL)
    if healthy:
        st.success("API Online")
        with st.expander("Health Payload", expanded=False):
            st.json(health_info)
    else:
        st.error("API Unreachable")
        st.caption(health_info.get("error", "Unknown error"))

    st.divider()
    st.header("Inference Parameters")
    machine_id = st.text_input("Machine ID", value="machine_01")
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
        )

    st.metric("Alert Threshold", f"{threshold:.2f}")
    if st.button("Clear Prediction History", use_container_width=True):
        st.session_state.history = []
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

    st.subheader("Alert Message")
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
        st.error(f"🚨 {alert_msg}")
    elif severity == "warning":
        st.warning(f"⚠️ {alert_msg}")
    elif severity == "info":
        st.info(f"⏳ {alert_msg}")
    else:
        st.success(f"✅ {alert_msg}")
else:
    st.subheader("Alert Message")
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
        json_text = st.text_area("47-Feature JSON", value=sample_json, height=320)
        try:
            parsed_json = json.loads(json_text)
            if isinstance(parsed_json, dict):
                features_dict = {str(k): float(v) for k, v in parsed_json.items()}
            else:
                st.warning("JSON must be an object mapping feature names to numeric values.")
        except Exception as exc:
            st.warning(f"Invalid JSON: {exc}")

    if st.button("Run Prediction", type="primary", disabled=not healthy or features_dict is None):
        payload = build_payload(machine_id, timestamp_str, model_type, features_dict)
        try:
            raw_resp = call_predict(API_URL, payload)
            entry = record_prediction(machine_id, timestamp_str, model_type, raw_resp, threshold)
            st.success("Prediction received.")
            with st.expander("Latest API Response", expanded=True):
                st.json(entry["raw"])
            st.rerun()
        except requests.HTTPError as exc:
            st.error(f"API error ({exc.response.status_code}): {exc.response.text}")
        except Exception as exc:
            st.error(f"Request failed: {exc}")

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
            except Exception as exc:
                errors += 1
                st.error(f"Step {i + 1} failed: {exc}")
                break
            progress.progress((i + 1) / int(n_steps))

        if errors == 0:
            st.success(f"Completed {n_steps} sequential predictions for `{machine_id}`.")
            st.rerun()

with tab_csv:
    st.subheader("Upload CSV for Sequential Replay")
    st.caption(
        "CSV should contain the 47 feature columns (and optionally `machine_id` and `timestamp`)."
    )
    uploaded = st.file_uploader("Choose a CSV file", type=["csv"])
    if uploaded is not None:
        df_csv = pd.read_csv(uploaded)
        st.dataframe(df_csv.head(10), use_container_width=True)

        missing = [c for c in feature_names if c not in df_csv.columns]
        if missing:
            st.warning(
                f"Missing {len(missing)} expected feature columns (e.g., {missing[:5]}). "
                "If your CSV has 47 numeric feature columns in order, you can map them by position."
            )
            use_positional = st.checkbox("Map first 47 numeric columns by position", value=False)
        else:
            use_positional = False

        max_rows = st.number_input(
            "Rows to replay", min_value=1, max_value=len(df_csv), value=min(len(df_csv), 50)
        )

        if st.button("Replay CSV Rows", type="primary", disabled=not healthy or (bool(missing) and not use_positional)):
            progress = st.progress(0)
            numeric_cols = df_csv.select_dtypes(include=[np.number]).columns.tolist()

            for idx in range(int(max_rows)):
                row = df_csv.iloc[idx]
                row_mid = str(row["machine_id"]) if "machine_id" in df_csv.columns else machine_id
                row_ts = (
                    str(row["timestamp"])
                    if "timestamp" in df_csv.columns
                    else datetime.now(timezone.utc).isoformat()
                )
                if use_positional:
                    row_features = {
                        fname: float(row[col])
                        for fname, col in zip(feature_names, numeric_cols[: len(feature_names)])
                    }
                else:
                    row_features = {fname: float(row[fname]) for fname in feature_names}

                payload = build_payload(row_mid, row_ts, model_type, row_features)
                try:
                    raw_resp = call_predict(API_URL, payload)
                    record_prediction(row_mid, row_ts, model_type, raw_resp, threshold)
                except Exception as exc:
                    st.error(f"Row {idx} failed: {exc}")
                    break
                progress.progress((idx + 1) / int(max_rows))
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