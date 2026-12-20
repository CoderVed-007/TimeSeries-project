import time
import json
import threading
from collections import OrderedDict, deque
import joblib
import numpy as np
import pandas as pd
import torch
torch.backends.mkldnn.enabled = False
import xgboost as xgb

from modeling.train import MaintenanceLSTM, SEQ_LEN
from modeling.utils import build_temporal_features_if_needed


class StreamingMaintenanceMonitor:
    def __init__(
        self,
        model_path="models/xgb_maintenance.json",
        prep_path="models/preprocessor.joblib",
        config_path="models/alert_config.json",
    ):
        self.model = xgb.XGBClassifier()
        self.model.load_model(model_path)

        self.prep = joblib.load(prep_path)
        self.scaler = self.prep["scaler"]
        self.feature_cols = self.prep["feature_cols"]

        with open(config_path, "r") as f:
            self.threshold = json.load(f)["optimal_threshold"]

    def preprocess_row(self, row_dict: dict) -> np.ndarray:
        row_df = pd.DataFrame([row_dict])[self.feature_cols].astype(np.float32)
        vals = self.prep["imputer"].transform(row_df.values) if "imputer" in self.prep else row_df.values
        return np.nan_to_num(self.scaler.transform(vals), nan=0.0).astype(np.float32)

    def process_row(self, row_dict: dict) -> dict:
        """Process a single incoming telemetry row and output an alert status."""
        scaled = self.preprocess_row(row_dict)
        prob = float(self.model.predict_proba(scaled)[0, 1])
        is_alert = prob >= self.threshold
        return {
            "timestamp": str(row_dict.get("timestamp", "N/A")),
            "machine_id": str(row_dict.get("machine_id", "UNKNOWN")),
            "failure_probability": round(prob, 4),
            "threshold": self.threshold,
            "status": "MAINTENANCE_ALERT" if is_alert else "NORMAL",
        }


class DualMaintenanceMonitor:
    """Serves XGBoost, PyTorch LSTM (24-step per-machine sequence), or both."""

    def __init__(
        self,
        xgb_model_path="models/xgb_maintenance.json",
        lstm_model_path="models/lstm_maintenance.pt",
        prep_path="models/preprocessor.joblib",
        config_path="models/alert_config.json",
        lstm_threshold=0.5,
        seq_len=SEQ_LEN,
        hidden_dim=48,
        max_machines=200,
    ):
        self.xgb_monitor = StreamingMaintenanceMonitor(
            model_path=xgb_model_path,
            prep_path=prep_path,
            config_path=config_path,
        )
        self.threshold = self.xgb_monitor.threshold
        self.seq_len = seq_len
        self.lstm_threshold = lstm_threshold
        self.max_machines = max_machines
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

        input_dim = len(self.xgb_monitor.feature_cols)
        self.lstm_model = MaintenanceLSTM(input_dim=input_dim, hidden_dim=hidden_dim).to(self.device)
        state_dict = torch.load(lstm_model_path, map_location=self.device, weights_only=True)
        self.lstm_model.load_state_dict(state_dict)
        self.lstm_model.eval()

        self._buffer_lock = threading.Lock()
        self.machine_buffers: OrderedDict[str, deque] = OrderedDict()
        
        
    def _predict_lstm(self, machine_id: str, timestamp: str, scaled_row: np.ndarray) -> dict:
        with self._buffer_lock:
            buf = self.machine_buffers.get(machine_id)
            if buf is None:
                while len(self.machine_buffers) >= self.max_machines and self.machine_buffers:
                    self.machine_buffers.popitem(last=False)
                buf = deque(maxlen=self.seq_len)
                self.machine_buffers[machine_id] = buf
            else:
                self.machine_buffers.move_to_end(machine_id)

            buf.append(scaled_row[0])
            buf_len = len(buf)

            if buf_len < self.seq_len:
                return {
                    "timestamp": timestamp,
                    "machine_id": machine_id,
                    "failure_probability": None,
                    "threshold": self.lstm_threshold,
                    "status": "WARMING_UP",
                    "buffered_steps": buf_len,
                    "required_steps": self.seq_len,
                }

            seq_array = np.expand_dims(np.asarray(buf, dtype=np.float32), axis=0)

        with torch.no_grad():
            tensor_x = torch.from_numpy(seq_array).to(self.device)
            prob = float(torch.sigmoid(self.lstm_model(tensor_x)).squeeze().item())

        is_alert = prob >= self.lstm_threshold
        return {
            "timestamp": timestamp,
            "machine_id": machine_id,
            "failure_probability": round(prob, 4),
            "threshold": self.lstm_threshold,
            "status": "MAINTENANCE_ALERT" if is_alert else "NORMAL",
            "buffered_steps": buf_len,
        }

    def predict(self, row_dict: dict, model_type: str = "both") -> dict:
        model_key = model_type.lower()
        timestamp = str(row_dict.get("timestamp", "N/A"))
        machine_id = str(row_dict.get("machine_id", "UNKNOWN"))
        scaled_row = self.xgb_monitor.preprocess_row(row_dict)

        response = {
            "timestamp": timestamp,
            "machine_id": machine_id,
        }

        if model_key in ("xgboost", "xgb", "both"):
            prob = float(self.xgb_monitor.model.predict_proba(scaled_row)[0, 1])
            response["xgboost"] = {
                "failure_probability": round(prob, 4),
                "threshold": self.xgb_monitor.threshold,
                "status": "MAINTENANCE_ALERT" if prob >= self.xgb_monitor.threshold else "NORMAL",
            }

        if model_key in ("lstm", "both"):
            response["lstm"] = self._predict_lstm(machine_id, timestamp, scaled_row)

        if model_key not in ("xgboost", "xgb", "lstm", "both"):
            raise ValueError("model_type must be one of: 'xgboost', 'lstm', or 'both'")

        return response