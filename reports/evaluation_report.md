os.makedirs("reports", exist_ok=True)
with open("reports/evaluation_report.md", "w") as f:
    f.write("""# Predictive Maintenance — Sequence Modeling & Threshold Calibration Report

## 1. Experimental Setup & Leakage Prevention
- **Target Variable:** `failure_within_24h` (binary early-warning classification, 24-hour horizon)
- **Valid Row Filter:** Strictly filtered to `label_valid == True` (excludes stopped machines and right-censored end-of-series windows)
- **Splitting Strategy:** Machine-level split (`train` / `val` / `test` by `machine_id`) to ensure zero temporal or cross-machine leakage
- **Preprocessing:** Median imputation and `StandardScaler` fit exclusively on the training split across 47 temporal, rolling (6h/12h/24h), lag (1/3/6/12), trend, error, and maintenance features

## 2. Week 3: Comparative Model Evaluation (Test Set)

| Model | Threshold | PR-AUC | ROC-AUC | Precision | Recall | F1-Score | False Positive Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost Classifier** | 0.50 | 0.7963 | 0.9702 | 0.5631 | 0.8639 | 0.6818 | 3.25% |
| **PyTorch LSTM (24-step)** | 0.50 | **0.8811** | **0.9931** | 0.6713 | **0.8954** | **0.7673** | 2.12% |
| **XGBoost (Calibrated)** | **0.89** | 0.7963 | 0.9702 | **0.7950** | 0.7039 | 0.7467 | **0.88%** |

### Key Findings
1. **Temporal Sequence Advantage:** The 24-step PyTorch LSTM outperformed XGBoost at the default `0.50` threshold across every metric (`0.8811` PR-AUC vs. `0.7963`, `0.7673` F1 vs. `0.6818`), demonstrating that sequential modeling captures multi-step sensor degradation trajectories.
2. **Low False-Positive Control:** Calibrating the confidence threshold on the validation split under a `<= 3%` FPR constraint shifted the decision cutoff to `0.89`, reducing the test False Positive Rate from `3.25%` to **`0.88%`** (`2,092` false positives vs. `235,956` true negatives) while maintaining `79.50%` precision and `70.39%` recall.

## 3. Week 4: Alerting Logic & Streaming Inference
- **Alert Threshold Configuration:** Stored in `models/alert_config.json` (`optimal_threshold = 0.89`).
- **Streaming Simulator:** Implemented in `modeling/predict.py` (`StreamingMaintenanceMonitor`), ingesting single telemetry rows sequentially and emitting `NORMAL` or `MAINTENANCE_ALERT` statuses in real time.
""")