"""Every pipeline setting, one profile per dataset. Teammates: read values from here, don't hard-code.

    from pipeline.config import get_profile
    p = get_profile("azure")
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = "azure"


@dataclass(frozen=True)
class Profile:
    name: str
    raw_dir: Path
    sensors: list[str]
    units: dict[str, str]
    # Physically possible range per sensor. Outside = device error -> NaN.
    # NOT anomaly detection: real degradation must stay inside these limits.
    valid_range: dict[str, tuple[float, float]]
    freq: str                     # regular grid every machine is put on
    max_interp_gap: str           # only gaps this short (or shorter) are filled
    flatline: str                 # same value for this long = stuck sensor
    machine_off_gap: str          # no rows at all for longer than this = machine off
    horizon_hours: int = 24       # "probability of failure in the next 24 hours"
    rul_cap_hours: int = 7 * 24
    split_fractions: dict[str, float] = field(
        default_factory=lambda: {"train": 0.70, "val": 0.15, "test": 0.15})
    split_seed: int = 7

    @property
    def processed_dir(self) -> Path:
        return ROOT / "data" / "processed" / self.name

    def rows(self, duration: str) -> int:
        """Convert a duration like '2h' into a number of grid rows."""
        return int(pd.Timedelta(duration) / pd.Timedelta(self.freq))


PROFILES = {
    # Microsoft Azure Predictive Maintenance (Kaggle: arnabbiswas1/microsoft-azure-predictive-maintenance)
    # 100 machines, hourly, 2015. Timestamps have no timezone in the source; treated as UTC.
    "azure": Profile(
        name="azure",
        raw_dir=ROOT / "data" / "raw" / "azure",
        sensors=["volt", "rotate", "pressure", "vibration"],
        units={"volt": "V", "rotate": "rev/min", "pressure": "psi (source unit unstated)",
               "vibration": "source unit unstated"},
        valid_range={"volt": (0.0, 400.0), "rotate": (0.0, 3000.0),
                     "pressure": (0.0, 400.0), "vibration": (0.0, 200.0)},
        freq="1h",
        max_interp_gap="2h",
        flatline="6h",
        machine_off_gap="6h",
    ),
    # Synthetic factory data from scripts/generate_synthetic_data.py (1-minute, 20 machines)
    "synthetic": Profile(
        name="synthetic",
        raw_dir=ROOT / "data" / "raw",
        sensors=["temperature", "vibration", "pressure", "rpm", "current"],
        units={"temperature": "degC", "vibration": "mm/s RMS", "pressure": "bar",
               "rpm": "rev/min", "current": "A"},
        valid_range={"temperature": (-20.0, 150.0), "vibration": (0.0, 20.0),
                     "pressure": (1.0, 200.0), "rpm": (100.0, 5000.0), "current": (0.0, 100.0)},
        freq="1min",
        max_interp_gap="5min",
        flatline="60min",
        machine_off_gap="30min",
    ),
}


def get_profile(name: str = DEFAULT_DATASET) -> Profile:
    if name not in PROFILES:
        raise SystemExit(f"Unknown dataset '{name}'. Choose from: {', '.join(PROFILES)}")
    return PROFILES[name]
