# Predictive Maintenance: Data Pipeline & Integration

Goal of the project: turn sensor streams from 24/7 factory machines into
**"Warning: 87% probability of failure in the next 24 hours"** before the machine breaks.

![Pipeline flow](docs/pipeline_flow.png)

This module owns the data stage: it **ingests, cleans, integrates, labels and splits** the
data, and hands every other teammate one trusted dataset.

## Dataset: Microsoft Azure Predictive Maintenance

Main dataset ([Kaggle](https://www.kaggle.com/datasets/arnabbiswas1/microsoft-azure-predictive-maintenance)).
It is a realistic simulated benchmark published by Microsoft.

| File | Contents |
|---|---|
| `PdM_telemetry.csv` | 100 machines × hourly readings for all of 2015 = 876,100 rows: `volt`, `rotate` (RPM), `pressure`, `vibration` |
| `PdM_failures.csv` | 761 component failures (`comp1`–`comp4`). 42 of them happen at the same hour as another component on the same machine |
| `PdM_maint.csv` | 3,286 component replacements, from mid-2014 onwards |
| `PdM_errors.csv` | 3,919 non-fatal error events (`error1`–`error5`) |
| `PdM_machines.csv` | model (`model1`–`model4`) and age in years |

The source timestamps have no timezone; the pipeline treats them as UTC.
The dataset has no temperature or current sensor.

A second, **synthetic** dataset (`--dataset synthetic`) is kept for testing the cleaning code.
It is 1-minute data with deliberately messy gateway exports.

## Quick start

Run everything from inside this folder:

```bash
cd data_pipeline
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
# download Azure PdM (needs a Kaggle account / ~/.kaggle token)
.venv/bin/kaggle datasets download -d arnabbiswas1/microsoft-azure-predictive-maintenance -p data/raw/azure --unzip
.venv/bin/python -m pipeline.run                         # -> data/processed/azure/  (~2 s)

# optional: synthetic dataset
.venv/bin/python scripts/generate_synthetic_data.py
.venv/bin/python -m pipeline.run --dataset synthetic     # -> data/processed/synthetic/
```

## Pipeline stages

| Stage | What it does |
|---|---|
| **Ingest** (`ingest.py`) | Each dataset's loader maps it to one schema: `machine_id` (`M001`…), UTC `timestamp`, the sensor columns, and failures / maintenance / errors / machines tables |
| **Clean** (`clean.py`) | Sort and drop duplicates; impossible values → NaN; stuck sensors → NaN; regular time grid; fill only short gaps; flag machine-off periods. On Azure this finds nothing to fix, because the data is complete; on synthetic data it does real work |
| **Integrate** (`integrate.py`) | Joins errors and maintenance onto the sensor grid as count / flag columns |
| **Label** (`label.py`) | `failure_within_24h`, `hours_to_failure`, `rul_hours`, `upcoming_failure_type`; marks censored rows as `label_valid = False` |
| **Split** (`split.py`) | Train / val / test **by machine** (70 / 15 / 15) |
| **Validate** (`validate.py`) | Checks the output format; nothing is written if a check fails |

All thresholds are set per dataset in `pipeline/config.py`.

## Output: the data contract (`data/processed/azure/`)

### `sensor_clean.parquet`: one row per machine per hour (876,100 rows × 24 columns)

| Column | Type | Meaning |
|---|---|---|
| `machine_id` | str | `M001` … `M100` |
| `timestamp` | datetime UTC | regular hourly grid, no gaps, no duplicates |
| `volt`, `rotate`, `pressure`, `vibration` | float | hourly sensor readings |
| `error_error1` … `error_error5` | int | number of errors of that type in this hour |
| `maint_comp1` … `maint_comp4` | 0/1 | that component was replaced in this hour |
| `machine_running` | bool | False = no data (machine off) |
| `is_imputed` / `has_missing` | bool | a value was interpolated / is still missing |
| `failure_within_24h` | 0/1 | **main target** (classification) |
| `hours_to_failure` | float | hours until the next failure (NaN if none follows) |
| `rul_hours` | float | remaining useful life, capped at 168 h (regression target) |
| `upcoming_failure_type` | str | `comp1` … `comp4`, `comp1+comp2` etc. if two fail together, or `none` |
| `label_valid` | bool | **train and evaluate only on rows where this is True** |
| `split` | str | `train` / `val` / `test` |

Other files: `failures.parquet`, `maintenance.parquet` (includes the 400 replacements from
2014, before the sensor data starts), `errors.parquet`, `machines.parquet`, `splits.json`,
`quality_report.json`.

### Key numbers

- 873,700 label-valid rows; **2.05% positive**. The other 2,400 rows are each machine's last 24 h with no failure after them, so their label is unknown.
- Split: 70 train / 15 val / 15 test machines. Every split contains failures.
- The signal is there. In the 24 h before a failure:
  - comp1 failures: higher **volt** (191 vs 171)
  - comp2 failures: lower **rotate** (369 vs 447)
  - comp3 failures: higher **pressure** (125 vs 101)
  - comp4 failures: higher **vibration** (50 vs 40)
  - errors are 10–20× more frequent

## Rules for everyone downstream

1. **Filter on `label_valid == True`** before training or scoring.
2. **Use the `split` column as it is.** Never split rows randomly: neighbouring hours are nearly
   identical, so the test set leaks into training and the scores look fake.
3. **Compute rolling or lag features per machine** (`groupby("machine_id")`), using past data only.
4. **Time since last replacement** of each component is a strong feature. Compute it from
   `maintenance.parquet`, not from the `maint_*` columns, so that the 2014 history counts.
5. **Classes are imbalanced:** about 2% positive. Use PR-AUC, recall and F1, not accuracy.

```python
import pandas as pd
df = pd.read_parquet("data/processed/azure/sensor_clean.parquet")
train = df[(df.split == "train") & df.label_valid]
```

## Layout

```
pipeline/config.py      one Profile per dataset: sensors, ranges, grid, thresholds
pipeline/ingest.py      loaders: azure, synthetic  -> common schema
pipeline/clean.py       dedupe, range check, stuck sensors, regular grid, gap fill
pipeline/integrate.py   errors + maintenance joined onto the grid
pipeline/label.py       failure_within_24h, RUL, censoring
pipeline/split.py       train / val / test by machine
pipeline/validate.py    data-contract checks
pipeline/run.py         runs all stages (--dataset azure|synthetic)
scripts/generate_synthetic_data.py
docs/pipeline_flow.png / .svg
```
