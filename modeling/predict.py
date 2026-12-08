import time
import json
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from modeling.utils import build_temporal_features_if_needed


class StreamingMaintenanceMonitor:
    def __init__(
        self,
        model_path="models/xgb_maintenance.json",
        prep_path="models/preprocessor.joblib",
        config_path="models/alert_config.json"
    ):
        self.model = xgb.XGBClassifier()
        self.model.load_model(model_path)

        self.prep = joblib.load(prep_path)
        self.scaler = self.prep["scaler"]
        self.feature_cols = self.prep["feature_cols"]

        with open(config_path, "r") as f:
            self.threshold = json.load(f)["optimal_threshold"]

    def process_row(self, row_dict: dict) -> dict:
        """Process a single incoming telemetry row and output an alert status."""
        row_df = pd.DataFrame([row_dict])[self.feature_cols].astype(np.float32)
        vals = self.prep["imputer"].transform(row_df.values) if "imputer" in self.prep else row_df.values
        scaled = np.nan_to_num(self.scaler.transform(vals), nan=0.0)
        prob = float(self.model.predict_proba(scaled)[0, 1])
        is_alert = prob >= self.threshold
        return {
            "timestamp": str(row_dict.get("timestamp", "N/A")),
            "machine_id": str(row_dict.get("machine_id", "UNKNOWN")),
            "failure_probability": round(prob, 4),
            "threshold": self.threshold,
            "status": "MAINTENANCE_ALERT" if is_alert else "NORMAL"
        }


def simulate_streaming_demo(window_rows=36, delay_sec=0.15):
    monitor = StreamingMaintenanceMonitor()
    df = pd.read_parquet(monitor.prep["data_path"])
    df = build_temporal_features_if_needed(df)

    # Pick a held-out test machine that experiences an actual failure
    test_df = df[(df["split"] == "test") & (df["label_valid"] == True)].reset_index(drop=True)
    pos_indices = test_df.index[test_df["failure_within_24h"] == 1].tolist()

    if pos_indices:
        # Show 12 healthy hours followed by 24 warning hours on that test machine
        first_pos = pos_indices[0]
        target_machine = test_df.loc[first_pos, "machine_id"]
        m_df = test_df[test_df["machine_id"] == target_machine].reset_index(drop=True)
        m_pos = m_df.index[m_df["failure_within_24h"] == 1][0]
        start = max(0, m_pos - 12)
        stream_slice = m_df.iloc[start : start + window_rows]
    else:
        stream_slice = test_df.head(window_rows)

    print(f"Simulating real-time IoT sensor stream (Threshold = {monitor.threshold})...\n")
    for _, row in stream_slice.iterrows():
        result = monitor.process_row(row.to_dict())
        badge = "[ALERT]" if result["status"] == "MAINTENANCE_ALERT" else "[ OK  ]"
        print(
            f"{badge} Machine: {result['machine_id']} | Time: {result['timestamp']} | "
            f"Failure Prob: {result['failure_probability']:.4f} | Status: {result['status']}"
        )
        time.sleep(delay_sec)


if __name__ == "__main__":
    simulate_streaming_demo()
    
if os.path.exists("modeling/predict.py"):
    with open("modeling/predict.py", "r") as f:
        code = f.read()
    code = code.replace(
        "from modeling.train import build_temporal_features_if_needed",
        "from modeling.utils import build_temporal_features_if_needed"
    )
    with open("modeling/predict.py", "w") as f:
        f.write(code)