"""Single source of truth for every tunable in the PitWindow pipeline."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

DRY_COMPOUNDS: tuple[str, ...] = ("SOFT", "MEDIUM", "HARD")


@dataclass(frozen=True)
class Config:
    # --- storage -----------------------------------------------------------
    root: Path = Path("artifacts")
    fastf1_cache_dir: Path | None = None  # optional override (e.g. /content/fastf1_cache on Colab)

    # --- fuel correction ---------------------------------------------------
    start_fuel_kg: float = 110.0          # FIA maximum race fuel load
    fuel_effect_s_per_kg: float = 0.03    # typical lap-time cost of 1 kg of fuel

    # --- cleaning ----------------------------------------------------------
    slow_lap_ratio: float = 1.07          # drop laps > 107 % of the race median pace
    outlier_window: int = 7               # rolling-median window within a stint
    outlier_sigma: float = 3.5            # robust z-score cut-off

    # --- forecasting problem -----------------------------------------------
    horizon: int = 5                      # laps ahead to forecast
    n_lags: int = 3                       # laps of pace history used as tabular features
    min_history: int = 2                  # min valid laps among the last `n_lags`
    seq_len: int = 8                      # causal stint window length for 1D-CNN / GRU

    # --- splits ------------------------------------------------------------
    val_frac: float = 0.15
    test_frac: float = 0.15
    seed: int = 42
    min_races_for_split: int = 3          # need at least train + val + test

    # --- pit-wall ----------------------------------------------------------
    default_pit_loss_s: float = 22.0
    pit_loss_bounds: tuple[float, float] = (14.0, 35.0)  # plausibility filter
    min_stops_for_estimate: int = 3
    window_tolerance_s: float = 1.0       # "pit window" = within 1 s of optimum

    # --- derived paths -----------------------------------------------------
    @property
    def fastf1_cache(self) -> Path:
        return self.fastf1_cache_dir if self.fastf1_cache_dir is not None else self.root / "fastf1_cache"

    @property
    def race_cache_dir(self) -> Path:
        return self.root / "race_cache"

    @property
    def raw_path(self) -> Path:
        return self.root / "raw_laps.csv.gz"

    @property
    def dataset_path(self) -> Path:
        return self.root / "dataset.csv.gz"

    @property
    def splits_path(self) -> Path:
        return self.root / "splits.json"

    @property
    def pit_loss_path(self) -> Path:
        return self.root / "pit_loss.csv"

    @property
    def filter_report_path(self) -> Path:
        return self.root / "filter_report.csv"

    @property
    def model_path(self) -> Path:
        return self.root / "model.joblib"

    @property
    def reports_dir(self) -> Path:
        return self.root / "reports"

    @property
    def target_cols(self) -> list[str]:
        return [f"y_{h}" for h in range(1, self.horizon + 1)]
