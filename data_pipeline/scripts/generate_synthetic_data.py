"""
Generate a realistic *raw* IoT dataset for factory machines running 24/7.

Why synthetic?  Until the team settles on a real dataset this gives every
role something to work on that matches the project spec exactly:
temperature, vibration, pressure, RPM and motor current at 1-minute
resolution, with real failures and the gradual degradation that comes
before them.

It is deliberately *messy*, the way real gateway exports are, so the
pipeline has real work to do:

  * two gateway firmware versions with different column names, units
    (deg C vs deg F) and timestamp formats (UTC ISO vs IST day-first)
  * some machines have no RPM / current sensor ("if available")
  * packet loss (missing rows), short sensor dropouts, single NaNs
  * spikes / impossible values, a stuck (flat-lined) sensor
  * duplicate rows and a few out-of-order rows
  * no readings while the machine is down for repair

Outputs (data/raw/):
  sensors/machine_XX.csv.gz   one file per machine, as exported by its gateway
  failures.csv                failure log (machine, time, failure type)
  maintenance.csv             scheduled maintenance log
  machines.csv                machine metadata (model, install year, gateway)

Usage:
  .venv/bin/python scripts/generate_synthetic_data.py [--machines 20] [--days 60] [--seed 42]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

FAILURE_TYPES = ["bearing_wear", "overheating", "pressure_leak", "motor_fault"]
MODELS = ["CNC-A100", "CNC-A200", "PRESS-P50"]


def degradation_profile(n: int, fail_idx: list[int], leads: list[int]) -> list[np.ndarray]:
    """For each failure return an array 0..1 that ramps up (quadratically) before it."""
    profiles = []
    idx = np.arange(n)
    for f, lead in zip(fail_idx, leads):
        p = np.clip((idx - (f - lead)) / lead, 0.0, 1.0)
        p[idx > f] = 0.0
        profiles.append(p**2)
    return profiles


def pick_failure_times(rng, n, min_gap, margin_start, margin_end, k):
    times: list[int] = []
    tries = 0
    while len(times) < k and tries < 1000:
        tries += 1
        t = int(rng.integers(margin_start, n - margin_end))
        if all(abs(t - x) >= min_gap for x in times):
            times.append(t)
    return sorted(times)


def make_machine(rng, machine_id: str, start: pd.Timestamp, days: int,
                 has_rpm: bool, has_current: bool):
    n = days * 24 * 60
    ts = pd.date_range(start, periods=n, freq="min", tz="UTC")
    minutes_of_day = (np.arange(n) % 1440) / 1440.0

    # --- healthy baseline, machine-specific offsets ---------------------------
    load = 0.75 + 0.2 * np.sin(2 * np.pi * (minutes_of_day - 0.3)) + rng.normal(0, 0.03, n)
    temp = 38 + rng.normal(0, 1.5) + 4 * load + 1.5 * np.sin(2 * np.pi * minutes_of_day) + rng.normal(0, 0.4, n)
    vib = 0.42 + rng.normal(0, 0.03) + 0.05 * load + np.abs(rng.normal(0, 0.03, n))
    pres = 90 + rng.normal(0, 1.5) - 2 * load + rng.normal(0, 0.6, n)
    rpm = 1480 + rng.normal(0, 15) + 40 * load + rng.normal(0, 6, n)
    cur = 11 + rng.normal(0, 0.5) + 3 * load + rng.normal(0, 0.25, n)

    # --- failures: 1-3 per machine, each preceded by 2-5 days of degradation ---
    k = int(rng.integers(1, 4))
    fail_idx = pick_failure_times(rng, n, min_gap=8 * 1440, margin_start=6 * 1440, margin_end=1440, k=k)
    leads = [int(rng.integers(2 * 1440, 5 * 1440)) for _ in fail_idx]
    ftypes = [str(rng.choice(FAILURE_TYPES)) for _ in fail_idx]

    for prof, ftype in zip(degradation_profile(n, fail_idx, leads), ftypes):
        jitter = 1 + prof * rng.normal(0, 0.15, n)  # readings get erratic too
        if ftype == "bearing_wear":
            vib += prof * 0.9 * jitter
            temp += prof * 7
            cur += prof * 1.0
        elif ftype == "overheating":
            temp += prof * 28 * jitter
            cur += prof * 2.5
            vib += prof * 0.15
        elif ftype == "pressure_leak":
            pres -= prof * 22 * jitter
            vib += prof * 0.2
        elif ftype == "motor_fault":
            rpm -= prof * 220 * jitter
            cur += prof * 5 * jitter
            vib += prof * 0.3

    df = pd.DataFrame({
        "timestamp": ts,
        "temperature": temp.round(2),
        "vibration": vib.round(3),
        "pressure": pres.round(2),
        "rpm": rpm.round(1) if has_rpm else np.nan,
        "current": cur.round(2) if has_current else np.nan,
    })

    failures = pd.DataFrame({
        "machine_id": machine_id,
        "failure_time": ts[fail_idx],
        "failure_type": ftypes,
    })

    # --- downtime after each failure: 4-12 h of no data (machine is off) -------
    keep = np.ones(n, dtype=bool)
    for f in fail_idx:
        keep[f + 1: f + 1 + int(rng.integers(4 * 60, 12 * 60))] = False

    # --- scheduled maintenance every ~14 days, 2 h stop ------------------------
    maint_rows = []
    t = int(rng.integers(3 * 1440, 10 * 1440))
    while t < n - 1440:
        if all(abs(t - f) > 2 * 1440 for f in fail_idx):
            keep[t: t + 120] = False
            maint_rows.append({"machine_id": machine_id, "maintenance_time": ts[t],
                               "duration_min": 120, "type": "scheduled"})
        t += 14 * 1440 + int(rng.integers(-1440, 1440))
    maintenance = pd.DataFrame(maint_rows, columns=["machine_id", "maintenance_time", "duration_min", "type"])

    df = df[keep].reset_index(drop=True)
    return df, failures, maintenance


def make_messy(rng, df: pd.DataFrame) -> pd.DataFrame:
    """Inject the data-quality problems real gateways produce."""
    df = df.copy()
    n = len(df)
    sensors = ["temperature", "vibration", "pressure", "rpm", "current"]

    # packet loss: drop ~0.5% of rows
    df = df.drop(index=rng.choice(n, size=int(0.005 * n), replace=False))

    # sensor dropouts: 3-6 windows of 10-120 min where a sensor reads NaN
    for _ in range(int(rng.integers(3, 7))):
        s = str(rng.choice(sensors[:3]))
        i = int(rng.integers(0, len(df) - 200))
        df.iloc[i: i + int(rng.integers(10, 120)), df.columns.get_loc(s)] = np.nan

    # random single missing values
    for s in sensors:
        mask = rng.random(len(df)) < 0.003
        df.loc[mask, s] = np.nan

    # spikes / impossible values
    for s, bad in [("temperature", [-999, 850]), ("vibration", [-1, 45]),
                   ("pressure", [0, 999]), ("rpm", [0, 99999]), ("current", [-5, 400])]:
        mask = (rng.random(len(df)) < 0.0005) & df[s].notna()  # no spikes from absent sensors
        df.loc[mask, s] = rng.choice(bad, size=int(mask.sum()))

    # stuck sensor: vibration flat-lines for ~3 h
    i = int(rng.integers(0, len(df) - 300))
    df.iloc[i: i + 180, df.columns.get_loc("vibration")] = df["vibration"].iloc[i]

    # duplicates and a few out-of-order rows
    dups = df.sample(frac=0.002, random_state=int(rng.integers(1e9)))
    df = pd.concat([df, dups])
    df = df.sort_values("timestamp").reset_index(drop=True)
    swap = rng.choice(len(df) - 1, size=int(0.001 * len(df)), replace=False)
    order = np.arange(len(df))
    order[swap], order[swap + 1] = order[swap + 1], order[swap]
    return df.iloc[order].reset_index(drop=True)


def to_gateway_format(df: pd.DataFrame, machine_id: str, gateway: str) -> pd.DataFrame:
    """Gateway v2 (newer): UTC ISO, metric.  Gateway v1 (older): IST day-first, deg F, short names."""
    if gateway == "v2":
        out = df.copy()
        out.insert(0, "machine_id", machine_id)
        out["timestamp"] = out["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        return out
    out = pd.DataFrame({
        "device": machine_id,
        "time_ist": df["timestamp"].dt.tz_convert("Asia/Kolkata").dt.strftime("%d-%m-%Y %H:%M:%S"),
        "temp_F": (df["temperature"] * 9 / 5 + 32).round(2),
        "vib_mm_s": df["vibration"],
        "press_psi": (df["pressure"] * 14.5038).round(1),  # bar -> psi
        "rpm": df["rpm"],
        "curr_A": df["current"],
    })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machines", type=int, default=20)
    ap.add_argument("--days", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    start = pd.Timestamp("2026-01-01", tz="UTC")
    (RAW / "sensors").mkdir(parents=True, exist_ok=True)

    machines, all_fail, all_maint = [], [], []
    for m in range(1, args.machines + 1):
        mid = f"M{m:03d}"
        gateway = "v1" if m % 3 == 0 else "v2"
        has_rpm = m % 7 != 0
        has_current = m % 5 != 0
        df, fails, maint = make_machine(rng, mid, start, args.days, has_rpm, has_current)
        df = make_messy(rng, df)
        to_gateway_format(df, mid, gateway).to_csv(RAW / "sensors" / f"machine_{mid}.csv.gz", index=False)
        all_fail.append(fails)
        all_maint.append(maint)
        machines.append({"machine_id": mid, "model": str(rng.choice(MODELS)),
                         "install_year": int(rng.integers(2012, 2024)), "gateway": gateway,
                         "has_rpm_sensor": has_rpm, "has_current_sensor": has_current})
        print(f"{mid}: {len(df):>6} rows  gateway={gateway}  failures={len(fails)}")

    pd.DataFrame(machines).to_csv(RAW / "machines.csv", index=False)
    pd.concat(all_fail).to_csv(RAW / "failures.csv", index=False, date_format="%Y-%m-%dT%H:%M:%SZ")
    pd.concat(all_maint).to_csv(RAW / "maintenance.csv", index=False, date_format="%Y-%m-%dT%H:%M:%SZ")
    print(f"\nWrote raw data to {RAW}")


if __name__ == "__main__":
    main()
