with open("modeling/utils.py", "w") as f:
    f.write('''import numpy as np
import pandas as pd


def build_temporal_features_if_needed(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure rolling, lag, trend, error, and maintenance features exist per machine_id."""
    if any(c.endswith("_roll_mean_24") or c.endswith("_lag_1") for c in df.columns):
        return df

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
''')