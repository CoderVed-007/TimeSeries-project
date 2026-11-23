"""Data contract checks. The pipeline refuses to write output that breaks these."""

from __future__ import annotations

import pandas as pd

from .config import Profile
from .label import failure_events


def validate(df: pd.DataFrame, failures: pd.DataFrame, p: Profile) -> list[str]:
    errors: list[str] = []

    if df.duplicated(["machine_id", "timestamp"]).any():
        errors.append("duplicate (machine_id, timestamp) rows")

    step = pd.Timedelta(p.freq)
    gaps = df.groupby("machine_id")["timestamp"].diff().dropna()
    if not (gaps == step).all():
        errors.append(f"timestamps are not a regular {p.freq} grid")

    for s, (lo, hi) in p.valid_range.items():
        v = df[s].dropna()
        if len(v) and not v.between(lo, hi).all():
            errors.append(f"{s}: values outside valid range {lo}..{hi}")

    if str(df["timestamp"].dt.tz) != "UTC":
        errors.append("timestamps are not UTC")

    pos = df.loc[df["failure_within_24h"] == 1, "hours_to_failure"]
    if len(pos) and (pos > p.horizon_hours).any():
        errors.append("positive label with hours_to_failure beyond horizon")

    per_machine_split = df.groupby("machine_id")["split"].nunique()
    if (per_machine_split != 1).any() or df["split"].isna().any():
        errors.append("a machine is missing a split or appears in more than one")

    # the grid row at (or just before) every logged failure must be labelled positive
    fe = failure_events(failures)
    idx = df.set_index(["machine_id", "timestamp"])["failure_within_24h"]
    at = list(zip(fe["machine_id"], fe["failure_time"].dt.floor(p.freq)))
    hit = idx.reindex(at)
    if hit.isna().any():
        errors.append(f"{int(hit.isna().sum())} failures fall outside the sensor grid")
    if (hit.dropna() != 1).any():
        errors.append(f"{int((hit.dropna() != 1).sum())} failures not labelled positive")

    return errors
