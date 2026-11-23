"""Stage 2 - Cleaning: put each machine on a regular time grid with trustworthy values.

Per machine, in order:
  1. sort by time, drop duplicate timestamps
  2. impossible values (outside profile.valid_range) -> NaN
  3. stuck sensors (same value for >= profile.flatline) -> NaN
  4. reindex onto a full regular grid at profile.freq (missing rows appear as NaN)
  5. flag machine-off periods (no row at all for > profile.machine_off_gap)
  6. linearly fill gaps of <= profile.max_interp_gap, never longer ones

Smoothing / denoising is deliberately NOT done here: that belongs to the
"Resampling & Noise Reduction" stage so it can be tuned without touching this.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Profile


def run_lengths(mask: np.ndarray) -> np.ndarray:
    """For each True position, the length of the run of Trues it belongs to (0 where False)."""
    mask = np.asarray(mask, dtype=bool)
    out = np.zeros(len(mask), dtype=np.int64)
    if not mask.any():
        return out
    padded = np.concatenate([[0], mask.astype(np.int8), [0]])
    d = np.diff(padded)
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    for s, e in zip(starts, ends):
        out[s:e] = e - s
    return out


def flatline_mask(values: pd.Series, min_len: int) -> np.ndarray:
    """True where a non-NaN value repeats unchanged for >= min_len consecutive readings."""
    v = values.to_numpy()
    same_as_prev = np.zeros(len(v), dtype=bool)
    same_as_prev[1:] = (v[1:] == v[:-1]) & ~np.isnan(v[1:])
    # a run of k equal values = k-1 "same_as_prev" Trues; include the first element of the run
    run = run_lengths(same_as_prev)
    mask = run >= (min_len - 1)
    start_of_run = np.flatnonzero(mask[1:] & ~mask[:-1]) + 1
    if mask[0]:
        start_of_run = np.r_[0, start_of_run]
    mask[np.clip(start_of_run - 1, 0, None)] = True
    return mask


def clean_machine(df: pd.DataFrame, p: Profile) -> tuple[pd.DataFrame, dict]:
    machine_id = df["machine_id"].iloc[0]
    rep: dict = {"raw_rows": len(df)}

    df = df.sort_values("timestamp", kind="stable")
    dup = df["timestamp"].duplicated(keep="first")
    rep["duplicate_rows_dropped"] = int(dup.sum())
    df = df[~dup].set_index("timestamp")

    rep["out_of_range_set_nan"] = {}
    rep["flatline_set_nan"] = {}
    available = []
    for s in p.sensors:
        lo, hi = p.valid_range[s]
        bad = df[s].notna() & ~df[s].between(lo, hi)
        rep["out_of_range_set_nan"][s] = int(bad.sum())
        df.loc[bad, s] = np.nan
        # sensor counts as installed only if it produced real (in-range) readings;
        # a column holding nothing but error sentinels means "no sensor"
        if df[s].notna().mean() < 0.01:
            df[s] = np.nan
            continue
        available.append(s)
        flat = flatline_mask(df[s], p.rows(p.flatline))
        rep["flatline_set_nan"][s] = int(flat.sum())
        df.loc[flat, s] = np.nan
    rep["sensors_available"] = available

    # regular grid
    grid = pd.date_range(df.index.min(), df.index.max(), freq=p.freq, name="timestamp")
    row_present = pd.Series(True, index=df.index).reindex(grid, fill_value=False).to_numpy()
    df = df.reindex(grid)
    df["machine_id"] = machine_id
    rep["grid_rows"] = len(df)
    rep["missing_rows"] = int((~row_present).sum())

    # machine off = long stretch with no row at all (repairs, maintenance stops)
    off = run_lengths(~row_present) > p.rows(p.machine_off_gap)
    df["machine_running"] = ~off
    rep["machine_off_rows"] = int(off.sum())

    # fill only short gaps, and only while the machine is running
    imputed_any = np.zeros(len(df), dtype=bool)
    for s in available:
        isna = df[s].isna().to_numpy()
        short = (run_lengths(isna) <= p.rows(p.max_interp_gap)) & isna & ~off
        filled = df[s].interpolate(method="time", limit_area="inside")
        df.loc[short, s] = filled[short]
        imputed_any |= short & df[s].notna().to_numpy()
    df["is_imputed"] = imputed_any
    rep["rows_with_imputation"] = int(imputed_any.sum())

    running = df["machine_running"].to_numpy()
    still_missing = df[available].isna().any(axis=1).to_numpy() & running
    df["has_missing"] = still_missing
    rep["running_rows_still_missing"] = int(still_missing.sum())

    return df.reset_index(), rep


def clean_all(sensors: pd.DataFrame, p: Profile) -> tuple[pd.DataFrame, dict]:
    frames, report = [], {}
    for mid, g in sensors.groupby("machine_id", sort=True):
        cleaned, rep = clean_machine(g, p)
        frames.append(cleaned)
        report[mid] = rep
    out = pd.concat(frames, ignore_index=True)
    cols = ["machine_id", "timestamp", *p.sensors, "machine_running", "is_imputed", "has_missing"]
    return out[cols], report
