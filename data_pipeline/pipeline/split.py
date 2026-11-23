"""Stage 5 - Train / validation / test split, BY MACHINE.

Never split time-series rows randomly: neighbouring rows are almost identical,
so a random split leaks the test set into training and the scores look fake.
Holding out whole machines also answers the real question: "does the model work
on a machine it has never seen?"
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Profile


def split_machines(machine_ids, failures: pd.DataFrame, p: Profile) -> dict[str, list[str]]:
    ids = sorted(set(machine_ids))
    rng = np.random.default_rng(p.split_seed)
    has_failure = set(failures["machine_id"])

    for _ in range(100):  # reshuffle until val and test both contain failures
        order = list(rng.permutation(ids))
        n = len(order)
        n_val = max(1, round(n * p.split_fractions["val"]))
        n_test = max(1, round(n * p.split_fractions["test"]))
        splits = {
            "train": sorted(order[: n - n_val - n_test]),
            "val": sorted(order[n - n_val - n_test: n - n_test]),
            "test": sorted(order[n - n_test:]),
        }
        if all(has_failure & set(splits[k]) for k in ("val", "test")):
            return splits
    raise RuntimeError("Could not find a split where val and test both contain failures")


def assign_split(df: pd.DataFrame, splits: dict[str, list[str]]) -> pd.DataFrame:
    lookup = {m: k for k, ms in splits.items() for m in ms}
    df["split"] = df["machine_id"].map(lookup)
    return df
