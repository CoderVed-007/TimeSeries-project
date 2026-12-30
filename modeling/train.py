import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import glob
import time
import json
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
import torch
import torch.nn as nn
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix
)

torch.set_num_threads(1)

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

SEQ_LEN = 24


def build_temporal_features_if_needed(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure rolling, lag, trend, error, and maintenance features exist per machine_id."""
    if any(c.endswith("_roll_mean_24") or c.endswith("_lag_1") for c in df.columns):
        return df

    print("Generating per-machine rolling, lag, trend, error & maintenance features...", flush=True)
    df = df.sort_values(["machine_id", "timestamp"]).reset_index(drop=True)
    sensors = [c for c in ["volt", "rotate", "pressure", "vibration"] if c in df.columns]
    new_cols = {}
    g = df.groupby("machine_id", sort=False)

    for col in sensors:
        for w in (6, 12, 24):
            r = g[col].rolling(w, min_periods=1)
            new_cols[f"{col}_roll_mean_{w}"] = r.mean().reset_index(level=0, drop=True)
            new_cols[f"{col}_roll_std_{w}"] = r.std().fillna(0).reset_index(level=0, drop=True)
            new_cols[f"{col}_roll_min_{w}"] = r.min().reset_index(level=0, drop=True)
            new_cols[f"{col}_roll_max_{w}"] = r.max().reset_index(level=0, drop=True)
        for lag in (1, 3, 6, 12):
            new_cols[f"{col}_lag_{lag}"] = g[col].shift(lag).bfill()
        new_cols[f"{col}_diff_1"] = g[col].diff(1).fillna(0)
        new_cols[f"{col}_pct_1"] = g[col].pct_change(1, fill_method=None).replace([np.inf, -np.inf], 0).fillna(0)
        new_cols[f"{col}_diff_6"] = g[col].diff(6).fillna(0)

    err_cols = [c for c in df.columns if c.startswith("error_")]
    maint_cols = [c for c in df.columns if c.startswith("maint_")]
    if err_cols:
        err_sum = df[err_cols].sum(axis=1)
        new_cols["total_errors"] = err_sum
        new_cols["errors_roll_6"] = err_sum.groupby(df["machine_id"]).rolling(6, min_periods=1).sum().reset_index(level=0, drop=True)
        new_cols["errors_roll_24"] = err_sum.groupby(df["machine_id"]).rolling(24, min_periods=1).sum().reset_index(level=0, drop=True)
    if maint_cols:
        maint_sum = df[maint_cols].sum(axis=1)
        new_cols["total_maint"] = maint_sum
        new_cols["maint_roll_6"] = maint_sum.groupby(df["machine_id"]).rolling(6, min_periods=1).sum().reset_index(level=0, drop=True)
        new_cols["maint_roll_24"] = maint_sum.groupby(df["machine_id"]).rolling(24, min_periods=1).sum().reset_index(level=0, drop=True)

    return pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)


def locate_dataset() -> str:
    preferred = [
        "feature_engineering/outputs/feature_engineered.parquet",
        "data_pipeline/data/processed/azure/sensor_clean.parquet",
        "data_pipeline/data/processed/synthetic/sensor_clean.parquet",
    ]
    for path in preferred:
        if os.path.exists(path):
            return path
    found = glob.glob("**/sensor_clean.parquet", recursive=True)
    if found:
        return found[0]
    raise FileNotFoundError("Dataset not found. Run data_pipeline first.")


def build_machine_sequences(split_df, scaled_X, y_arr, seq_len, max_neg_samples=None):
    Xs, ys = [], []
    for _, grp in split_df.groupby("machine_id", sort=False):
        idx = grp.index.to_numpy()
        if len(idx) <= seq_len:
            continue
        m_X = scaled_X[idx]
        m_y = y_arr[idx][seq_len:]
        windows = np.lib.stride_tricks.sliding_window_view(m_X, seq_len, axis=0)[:-1]
        windows = np.swapaxes(windows, 1, 2)
        Xs.append(windows)
        ys.append(m_y)

    X_all = np.concatenate(Xs, axis=0)
    y_all = np.concatenate(ys, axis=0)

    if max_neg_samples is not None:
        rng = np.random.default_rng(42)
        pos_idx = np.where(y_all == 1)[0]
        neg_idx = np.where(y_all == 0)[0]
        if len(neg_idx) > max_neg_samples:
            neg_idx = rng.choice(neg_idx, size=max_neg_samples, replace=False)
        keep_idx = np.sort(np.concatenate([pos_idx, neg_idx]))
        X_all = X_all[keep_idx]
        y_all = y_all[keep_idx]

    return np.ascontiguousarray(X_all, dtype=np.float32), np.ascontiguousarray(y_all, dtype=np.float32)


class MaintenanceLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim=48):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=1, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 24),
            nn.ReLU(),
            nn.Linear(24, 1)
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


def predict_in_batches(model, X_np, batch_size=4096):
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(X_np), batch_size):
            bx = torch.from_numpy(X_np[i : i + batch_size])
            probs.append(torch.sigmoid(model(bx)).numpy())
    return np.concatenate(probs, axis=0)


def evaluate_metrics(y_true, y_probs, threshold=0.5):
    preds = (y_probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    return {
        "pr_auc": round(float(average_precision_score(y_true, y_probs)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_probs)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "false_positive_rate": round(float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0, 4)
    }


if __name__ == "__main__":
    DATA_PATH = locate_dataset()
    print(f"Loading dataset from: {DATA_PATH}", flush=True)
    df = pd.read_parquet(DATA_PATH)
    df = build_temporal_features_if_needed(df)

    df = df[df["label_valid"] == True].sort_values(["machine_id", "timestamp"]).reset_index(drop=True)

    TARGET_COL = "failure_within_24h"
    EXCLUDE_COLS = {
        "machine_id", "timestamp", "split", "label_valid",
        "failure_within_24h", "hours_to_failure", "rul_hours",
        "upcoming_failure_type", "machine_running", "is_imputed", "has_missing"
    }

    feature_cols = [
        c for c in df.select_dtypes(include=[np.number, bool]).columns
        if c not in EXCLUDE_COLS
    ]
    df[feature_cols] = df[feature_cols].astype(np.float32)

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_train = np.nan_to_num(scaler.fit_transform(imputer.fit_transform(train_df[feature_cols].values)), nan=0.0).astype(np.float32)
    X_val = np.nan_to_num(scaler.transform(imputer.transform(val_df[feature_cols].values)), nan=0.0).astype(np.float32)
    X_test = np.nan_to_num(scaler.transform(imputer.transform(test_df[feature_cols].values)), nan=0.0).astype(np.float32)

    y_train = train_df[TARGET_COL].astype(int).values
    y_val = val_df[TARGET_COL].astype(int).values
    y_test = test_df[TARGET_COL].astype(int).values

    joblib.dump({
        "imputer": imputer,
        "scaler": scaler,
        "feature_cols": feature_cols,
        "data_path": DATA_PATH
    }, "models/preprocessor.joblib")

    pos_weight = float(np.sum(y_train == 0) / max(np.sum(y_train == 1), 1))

    print("\n[1/2] Training XGBoost Classifier...", flush=True)
    xgb_model = xgb.XGBClassifier(
        n_estimators=400,
        max_depth=5,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=pos_weight,
        eval_metric="aucpr",
        early_stopping_rounds=30,
        random_state=42,
        n_jobs=1
    )
    xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=50)
    xgb_model.save_model("models/xgb_maintenance.json")

    xgb_val_probs = xgb_model.predict_proba(X_val)[:, 1]
    xgb_test_probs = xgb_model.predict_proba(X_test)[:, 1]

    print("\n[2/2] Building sequences for PyTorch LSTM...", flush=True)
    X_train_seq, y_train_seq = build_machine_sequences(train_df, X_train, y_train, SEQ_LEN, max_neg_samples=35000)
    X_val_seq, y_val_seq = build_machine_sequences(val_df, X_val, y_val, SEQ_LEN)
    X_test_seq, y_test_seq = build_machine_sequences(test_df, X_test, y_test, SEQ_LEN)

    print(f"LSTM Sequences -> Train: {X_train_seq.shape} | Val: {X_val_seq.shape} | Test: {X_test_seq.shape}", flush=True)

    seq_pos_weight = float(np.sum(y_train_seq == 0) / max(np.sum(y_train_seq == 1), 1))
    lstm_model = MaintenanceLSTM(X_train.shape[1])
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([seq_pos_weight]))
    optimizer = torch.optim.Adam(lstm_model.parameters(), lr=1e-3)

    BATCH_SIZE = 1024
    EPOCHS = 5
    num_samples = len(X_train_seq)
    total_batches = (num_samples + BATCH_SIZE - 1) // BATCH_SIZE
    rng = np.random.default_rng(42)

    print(f"Starting LSTM training: {EPOCHS} epochs, {total_batches} batches/epoch...", flush=True)
    best_val_ap = -1.0

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        lstm_model.train()
        perm = rng.permutation(num_samples)
        running_loss = 0.0

        for step in range(1, total_batches + 1):
            start = (step - 1) * BATCH_SIZE
            batch_idx = perm[start : start + BATCH_SIZE]
            bx = torch.from_numpy(X_train_seq[batch_idx])
            by = torch.from_numpy(y_train_seq[batch_idx])

            optimizer.zero_grad()
            loss = criterion(lstm_model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lstm_model.parameters(), max_norm=1.0)
            optimizer.step()
            running_loss += loss.item()

            if step % 10 == 0 or step == total_batches or step == 1:
                print(
                    f"  [Epoch {epoch}/{EPOCHS}] Batch {step}/{total_batches} "
                    f"({100.0 * step / total_batches:.0f}%) | Loss: {running_loss / step:.4f}",
                    flush=True
                )

        val_probs = predict_in_batches(lstm_model, X_val_seq)
        val_ap = average_precision_score(y_val_seq, val_probs)
        print(f"--> Epoch {epoch}/{EPOCHS} done in {time.time() - t0:.1f}s | Val PR-AUC: {val_ap:.4f}\n", flush=True)

        if val_ap > best_val_ap:
            best_val_ap = val_ap
            torch.save(lstm_model.state_dict(), "models/lstm_maintenance.pt")

    lstm_model.load_state_dict(torch.load("models/lstm_maintenance.pt"))
    lstm_val_probs = predict_in_batches(lstm_model, X_val_seq)
    lstm_test_probs = predict_in_batches(lstm_model, X_test_seq)

    comparison = {
        "dataset_path": DATA_PATH,
        "feature_count": len(feature_cols),
        "xgboost_test_threshold_0.5": evaluate_metrics(y_test, xgb_test_probs, 0.5),
        "lstm_test_threshold_0.5": evaluate_metrics(y_test_seq, lstm_test_probs, 0.5)
    }

    np.savez(
        "models/predictions.npz",
        y_val=y_val, xgb_val_probs=xgb_val_probs,
        y_test=y_test, xgb_test_probs=xgb_test_probs,
        y_val_seq=y_val_seq, lstm_val_probs=lstm_val_probs,
        y_test_seq=y_test_seq, lstm_test_probs=lstm_test_probs
    )

    with open("reports/model_comparison.json", "w") as f:
        json.dump(comparison, f, indent=4)

    print("=== Comparative Evaluation Report ===", flush=True)
    print(json.dumps(comparison, indent=4), flush=True)