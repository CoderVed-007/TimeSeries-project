import json
import numpy as np
from sklearn.metrics import f1_score, confusion_matrix

data = np.load("models/predictions.npz")
y_val, val_probs = data["y_val"], data["xgb_val_probs"]
y_test, test_probs = data["y_test"], data["xgb_test_probs"]

MAX_ALLOWED_FPR = 0.03  # Target <= 3% false alarms to prevent unnecessary halts
best_thresh, best_f1 = 0.50, -1.0
calibration_curve = []

for thresh in np.linspace(0.10, 0.95, 86):
    preds = (val_probs >= thresh).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_val, preds).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    f1 = f1_score(y_val, preds, zero_division=0)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    calibration_curve.append({
        "threshold": round(float(thresh), 3),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1": round(float(f1), 4),
        "fpr": round(float(fpr), 4)
    })

    if fpr <= MAX_ALLOWED_FPR and f1 > best_f1:
        best_f1 = f1
        best_thresh = float(thresh)

test_preds = (test_probs >= best_thresh).astype(int)
tn, fp, fn, tp = confusion_matrix(y_test, test_preds).ravel()

alert_config = {
    "model": "XGBoost",
    "optimal_threshold": round(best_thresh, 3),
    "max_fpr_constraint": MAX_ALLOWED_FPR,
    "test_metrics_at_threshold": {
        "precision": round(float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0, 4),
        "recall": round(float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0, 4),
        "f1_score": round(float(f1_score(y_test, test_preds, zero_division=0)), 4),
        "false_positive_rate": round(float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0, 4),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_negatives": int(tn)
    }
}

with open("models/alert_config.json", "w") as f:
    json.dump(alert_config, f, indent=4)
with open("reports/threshold_calibration.json", "w") as f:
    json.dump(calibration_curve, f, indent=4)

print("=== Calibrated Alert Configuration ===")
print(json.dumps(alert_config, indent=4))