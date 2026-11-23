"""Stage 4 - Labelling: attach the prediction targets to every grid row.

Columns added:
    hours_to_failure       hours until this machine's next failure (NaN if none follows)
    failure_within_24h     1 if a failure happens within profile.horizon_hours, else 0
                           -> target for "87% probability of failure in next 24 h"
    rul_hours              remaining useful life, capped at profile.rul_cap_hours (regression target)
    upcoming_failure_type  what fails inside the horizon ("comp1", "comp1+comp2" if two
                           components fail together), "none" otherwise
    label_valid            False where the label cannot be trusted:
                             * machine not running, or
                             * right-censored: no failure seen and less than the
                               horizon of data left, so we can't know the answer.
                           Train and evaluate ONLY on rows with label_valid == True.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Profile


def failure_events(failures: pd.DataFrame) -> pd.DataFrame:
    """One row per (machine, time): components failing in the same instant are combined."""
    return (failures.groupby(["machine_id", "failure_time"], as_index=False)["failure_type"]
                    .agg(lambda s: "+".join(sorted(set(s)))))


def label_all(df: pd.DataFrame, failures: pd.DataFrame, p: Profile) -> pd.DataFrame:
    df = df.sort_values(["machine_id", "timestamp"]).reset_index(drop=True)
    horizon = pd.Timedelta(hours=p.horizon_hours)
    fe = failure_events(failures)

    # merge_asof needs both sides sorted by time globally; restore row order afterwards
    left = df[["machine_id", "timestamp"]].reset_index().sort_values("timestamp", kind="stable")
    right = (fe.rename(columns={"failure_time": "next_failure_time"})
               .assign(timestamp=lambda d: d["next_failure_time"])
               .sort_values("timestamp"))
    left["timestamp"] = left["timestamp"].astype(right["timestamp"].dtype)
    nxt = (pd.merge_asof(left, right, on="timestamp", by="machine_id", direction="forward")
             .set_index("index").sort_index())
    hours = (nxt["next_failure_time"] - nxt["timestamp"]).dt.total_seconds() / 3600

    data_end = df.groupby("machine_id")["timestamp"].transform("max")
    censored = hours.isna() & ((data_end - df["timestamp"]) < horizon)

    within = (hours <= p.horizon_hours).fillna(False)
    df["hours_to_failure"] = hours.astype("float64")
    df["failure_within_24h"] = within.astype("int8")
    df["rul_hours"] = np.minimum(hours.fillna(p.rul_cap_hours), p.rul_cap_hours).astype("float64")
    df["upcoming_failure_type"] = np.where(within, nxt["failure_type"], "none")
    df["label_valid"] = df["machine_running"] & ~censored
    return df
