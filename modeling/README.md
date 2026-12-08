with open("modeling/README.md", "w") as f:
    f.write("""# Predictive Maintenance — ML Modeling, Calibration & Streaming Inference

## Structure
- `modeling/utils.py`: Per-machine rolling, lag, trend, error, and maintenance feature builder.
- `modeling/train.py`: Trains XGBoost and PyTorch LSTM models using the machine-level `split` column and `label_valid == True` filter.
- `modeling/calibrate.py`: Optimizes the alert probability threshold on validation machines to keep False Positive Rate `<= 3%`.
- `modeling/predict.py`: Simulates row-by-row IoT telemetry streaming and outputs `NORMAL` or `MAINTENANCE_ALERT`.

## How to Run
- Train models: `python3 -m modeling.train`
- Calibrate alert threshold: `python3 -m modeling.calibrate`
- Run streaming inference: `python3 -m modeling.predict`
""")