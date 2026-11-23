"""Run the full data pipeline:  raw data  ->  clean, integrated, labelled, split dataset.

    .venv/bin/python -m pipeline.run                     # Azure Predictive Maintenance (default)
    .venv/bin/python -m pipeline.run --dataset synthetic

Outputs in data/processed/<dataset>/:
    sensor_clean.parquet   regular time grid, all machines: sensors + events + labels + split
    failures.parquet       failure log (UTC)
    maintenance.parquet    maintenance log (UTC), including events before the sensor data starts
    errors.parquet         error log (UTC)
    machines.parquet       machine metadata
    splits.json            which machines are train / val / test
    quality_report.json    what was fixed, per machine
"""

from __future__ import annotations

import argparse
import json
import time

from .clean import clean_all
from .config import DEFAULT_DATASET, PROFILES, get_profile
from .ingest import load
from .integrate import integrate
from .label import label_all
from .split import assign_split, split_machines
from .validate import validate


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=DEFAULT_DATASET, choices=list(PROFILES))
    p = get_profile(ap.parse_args().dataset)

    t0 = time.time()
    out = p.processed_dir
    out.mkdir(parents=True, exist_ok=True)
    print(f"Dataset: {p.name}  (grid {p.freq}, horizon {p.horizon_hours} h)")

    print("1/6 ingest ...")
    sensors, events, ingest_rep = load(p)
    print(f"    {len(sensors):,} raw readings, {len(events['failures'])} failure records")

    print("2/6 clean ...")
    clean, clean_rep = clean_all(sensors, p)

    print("3/6 integrate events ...")
    merged, integrate_rep = integrate(clean, events, p)

    print("4/6 label ...")
    labelled = label_all(merged, events["failures"], p)

    print("5/6 split ...")
    splits = split_machines(labelled["machine_id"], events["failures"], p)
    labelled = assign_split(labelled, splits)

    print("6/6 validate ...")
    errors = validate(labelled, events["failures"], p)
    if errors:
        raise SystemExit("Validation failed:\n  - " + "\n  - ".join(errors))

    labelled.to_parquet(out / "sensor_clean.parquet", index=False)
    for name, df in events.items():
        df.to_parquet(out / f"{name}.parquet", index=False)
    (out / "splits.json").write_text(json.dumps(splits, indent=2))

    valid = labelled[labelled["label_valid"]]
    summary = {
        "dataset": p.name,
        "rows": len(labelled),
        "columns": list(labelled.columns),
        "machines": labelled["machine_id"].nunique(),
        "failure_records": len(events["failures"]),
        "time_range_utc": [str(labelled["timestamp"].min()), str(labelled["timestamp"].max())],
        "label_valid_rows": len(valid),
        "positive_rate_valid": round(float(valid["failure_within_24h"].mean()), 4),
        "per_split": {
            k: {"machines": len(v),
                "valid_rows": int((valid["split"] == k).sum()),
                "positive_rows": int(valid.loc[valid["split"] == k, "failure_within_24h"].sum())}
            for k, v in splits.items()
        },
    }
    report = {"summary": summary, "ingest": ingest_rep, "integrate": integrate_rep, "clean": clean_rep}
    (out / "quality_report.json").write_text(json.dumps(report, indent=2, default=str))

    print(json.dumps({k: v for k, v in summary.items() if k != "columns"}, indent=2))
    print(f"\nDone in {time.time() - t0:.1f}s -> {out}")


if __name__ == "__main__":
    main()
