"""Stage 1 - Ingestion: read every raw source and map it onto one canonical schema.

Whatever the dataset, `load(profile)` returns:

  sensors      machine_id (str), timestamp (UTC), one float column per profile sensor
  failures     machine_id, failure_time (UTC), failure_type
  maintenance  machine_id, maintenance_time (UTC), component
  errors       machine_id, error_time (UTC), error_id        (empty if the dataset has none)
  machines     machine_id, plus whatever metadata the dataset has

To add a dataset: write a `_load_<name>` function returning that dict, register
it in LOADERS, and add a Profile in config.py. Nothing downstream changes.
"""

from __future__ import annotations

import pandas as pd

from .config import Profile

EVENT_COLUMNS = {
    "failures": ["machine_id", "failure_time", "failure_type"],
    "maintenance": ["machine_id", "maintenance_time", "component"],
    "errors": ["machine_id", "error_time", "error_id"],
}


# --------------------------------------------------------------------------- Azure
def _azure_machine_id(s: pd.Series) -> pd.Series:
    return "M" + s.astype(int).astype(str).str.zfill(3)


def _azure_time(s: pd.Series) -> pd.Series:
    # source timestamps carry no timezone; treated as UTC
    return pd.to_datetime(s, format="%Y-%m-%d %H:%M:%S").dt.tz_localize("UTC")


def _load_azure(p: Profile) -> tuple[pd.DataFrame, dict, dict]:
    d = p.raw_dir
    need = ["PdM_telemetry.csv", "PdM_failures.csv", "PdM_maint.csv", "PdM_errors.csv", "PdM_machines.csv"]
    missing = [f for f in need if not (d / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing {missing} in {d}. Download with:\n  .venv/bin/kaggle datasets download "
            f"-d arnabbiswas1/microsoft-azure-predictive-maintenance -p {d} --unzip")

    tel = pd.read_csv(d / "PdM_telemetry.csv")
    sensors = pd.DataFrame({"machine_id": _azure_machine_id(tel["machineID"]),
                            "timestamp": _azure_time(tel["datetime"])})
    for s in p.sensors:
        sensors[s] = pd.to_numeric(tel[s], errors="coerce").astype("float64")

    f = pd.read_csv(d / "PdM_failures.csv")
    m = pd.read_csv(d / "PdM_maint.csv")
    e = pd.read_csv(d / "PdM_errors.csv")
    mc = pd.read_csv(d / "PdM_machines.csv")
    events = {
        "failures": pd.DataFrame({"machine_id": _azure_machine_id(f["machineID"]),
                                  "failure_time": _azure_time(f["datetime"]),
                                  "failure_type": f["failure"].astype(str)}),
        "maintenance": pd.DataFrame({"machine_id": _azure_machine_id(m["machineID"]),
                                     "maintenance_time": _azure_time(m["datetime"]),
                                     "component": m["comp"].astype(str)}),
        "errors": pd.DataFrame({"machine_id": _azure_machine_id(e["machineID"]),
                                "error_time": _azure_time(e["datetime"]),
                                "error_id": e["errorID"].astype(str)}),
        "machines": pd.DataFrame({"machine_id": _azure_machine_id(mc["machineID"]),
                                  "model": mc["model"].astype(str), "age_years": mc["age"]}),
    }
    report = {"PdM_telemetry.csv": {"rows": len(tel)}, "PdM_failures.csv": {"rows": len(f)},
              "PdM_maint.csv": {"rows": len(m)}, "PdM_errors.csv": {"rows": len(e)},
              "PdM_machines.csv": {"rows": len(mc)}}
    return sensors, events, report


# ----------------------------------------------------------------------- Synthetic
def _from_gateway_v2(df: pd.DataFrame) -> pd.DataFrame:
    """Newer gateway: UTC ISO timestamps, metric units, canonical names."""
    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], format="%Y-%m-%dT%H:%M:%SZ", utc=True)
    return out


def _from_gateway_v1(df: pd.DataFrame) -> pd.DataFrame:
    """Older gateway: local IST day-first timestamps, deg F, psi, short names."""
    ts = pd.to_datetime(df["time_ist"], format="%d-%m-%Y %H:%M:%S")
    return pd.DataFrame({
        "machine_id": df["device"],
        "timestamp": ts.dt.tz_localize("Asia/Kolkata").dt.tz_convert("UTC"),
        "temperature": (df["temp_F"] - 32) * 5 / 9,
        "vibration": df["vib_mm_s"],
        "pressure": df["press_psi"] / 14.5038,
        "rpm": df["rpm"],
        "current": df["curr_A"],
    })


GATEWAY_SCHEMAS = {
    "gateway_v2": ({"machine_id", "timestamp", "temperature", "vibration", "pressure"}, _from_gateway_v2),
    "gateway_v1": ({"device", "time_ist", "temp_F", "vib_mm_s", "press_psi"}, _from_gateway_v1),
}


def _detect_gateway(columns) -> str:
    cols = set(columns)
    for name, (required, _) in GATEWAY_SCHEMAS.items():
        if required <= cols:
            return name
    raise ValueError(f"Unknown sensor file schema, columns = {sorted(cols)}")


def _load_synthetic(p: Profile) -> tuple[pd.DataFrame, dict, dict]:
    files = sorted((p.raw_dir / "sensors").glob("*.csv*"))
    if not files:
        raise FileNotFoundError(f"No sensor files in {p.raw_dir / 'sensors'}. "
                                "Run scripts/generate_synthetic_data.py first.")
    frames, report = [], {}
    for f in files:
        raw = pd.read_csv(f)
        schema = _detect_gateway(raw.columns)
        df = GATEWAY_SCHEMAS[schema][1](raw)
        for s in p.sensors:
            if s not in df.columns:
                df[s] = float("nan")
            df[s] = pd.to_numeric(df[s], errors="coerce").astype("float64")
        df["machine_id"] = df["machine_id"].astype(str)
        frames.append(df[["machine_id", "timestamp", *p.sensors]])
        report[f.name] = {"schema": schema, "rows": len(df)}

    fail = pd.read_csv(p.raw_dir / "failures.csv")
    fail["failure_time"] = pd.to_datetime(fail["failure_time"], utc=True)
    maint = pd.read_csv(p.raw_dir / "maintenance.csv")
    maint["maintenance_time"] = pd.to_datetime(maint["maintenance_time"], utc=True)
    maint = maint.rename(columns={"type": "component"})
    events = {
        "failures": fail,
        "maintenance": maint,
        "errors": pd.DataFrame(columns=EVENT_COLUMNS["errors"]),
        "machines": pd.read_csv(p.raw_dir / "machines.csv"),
    }
    return pd.concat(frames, ignore_index=True), events, report


LOADERS = {"azure": _load_azure, "synthetic": _load_synthetic}


def load(p: Profile) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict]:
    sensors, events, report = LOADERS[p.name](p)
    sensors["machine_id"] = sensors["machine_id"].astype(str)
    for name, cols in EVENT_COLUMNS.items():
        df = events[name]
        missing = set(cols) - set(df.columns)
        if missing:
            raise ValueError(f"{name} table is missing columns {missing}")
        df["machine_id"] = df["machine_id"].astype(str)
        events[name] = df.sort_values(cols[:2]).reset_index(drop=True)
    events["machines"]["machine_id"] = events["machines"]["machine_id"].astype(str)
    return sensors, events, report
