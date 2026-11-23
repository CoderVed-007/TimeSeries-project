"""Stage 3 - Integration: join the event logs onto the sensor grid.

Adds, per machine and grid timestamp:
    error_<id>     number of error events of that type in this interval   (e.g. error_error1)
    maint_<comp>   1 if that component was serviced/replaced in this interval (e.g. maint_comp2)

Events are aligned by flooring their time to the grid frequency. Events outside
the sensor time range (e.g. Azure maintenance from 2014) can't be placed on the
grid; they are still kept in maintenance.parquet / errors.parquet, which Feature
Engineering needs for "time since last replacement".
"""

from __future__ import annotations

import pandas as pd

from .config import Profile


def _pivot_events(df: pd.DataFrame, time_col: str, key_col: str, prefix: str,
                  p: Profile, binary: bool) -> pd.DataFrame:
    e = df[["machine_id", time_col, key_col]].copy()
    e["timestamp"] = e[time_col].dt.floor(p.freq)
    e["col"] = prefix + e[key_col].astype(str)
    counts = e.groupby(["machine_id", "timestamp", "col"]).size().unstack("col", fill_value=0)
    if binary:
        counts = (counts > 0).astype("int8")
    return counts.astype("int16" if not binary else "int8").reset_index()


def integrate(grid: pd.DataFrame, events: dict[str, pd.DataFrame], p: Profile) -> tuple[pd.DataFrame, dict]:
    rep: dict = {}
    out = grid
    span = grid.groupby("machine_id")["timestamp"].agg(["min", "max"])

    for name, time_col, key_col, prefix, binary in [
        ("errors", "error_time", "error_id", "error_", False),
        ("maintenance", "maintenance_time", "component", "maint_", True),
    ]:
        ev = events[name]
        if ev.empty:
            rep[name] = {"events": 0, "placed_on_grid": 0, "columns": []}
            continue
        s = span.reindex(ev["machine_id"]).reset_index(drop=True)
        t = ev[time_col].dt.floor(p.freq).reset_index(drop=True)
        inside = ((t >= s["min"]) & (t <= s["max"])).to_numpy()
        wide = _pivot_events(ev[inside], time_col, key_col, prefix, p, binary)
        cols = [c for c in wide.columns if c not in ("machine_id", "timestamp")]
        out = out.merge(wide, on=["machine_id", "timestamp"], how="left")
        out[cols] = out[cols].fillna(0).astype(wide[cols].dtypes.to_dict())
        rep[name] = {"events": len(ev), "placed_on_grid": int(inside.sum()),
                     "outside_sensor_range": int((~inside).sum()), "columns": cols}
    return out, rep
