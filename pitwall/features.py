"""Clean laps -> supervised dataset: one row per lap, 5 future-pace targets.

Target design
-------------
Absolute pace differs by track (80 s vs 100 s), car and driver, which would swamp the
tyre signal. So every target is expressed *relative to the driver's current pace*:

    pace_ref = mean fuel-corrected pace of the last `n_lags` laps
    y_h      = pace(t + h) - pace_ref          for h = 1..horizon

A forecast in seconds is `pace_ref + y_hat_h`, and its error equals the error on `y_h`.
Targets only look at laps of the *same stint*, so a pit stop never leaks into them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .clean import STINT_KEYS
from .config import Config

# Signals whose absolute level is track-specific; the model sees them relative to the race median.
# (In live use the median would come from practice running.)
RELATIVE_COLUMNS = ["SpeedI1", "SpeedI2", "SpeedFL", "SpeedST", "full_throttle_frac", "brake_frac", "coast_frac"]

BASE_NUMERIC = [
    "TyreLife", "stint_lap", "FreshTyre", "fuel_kg", "deg_so_far", "Position",
    "TrackTemp", "AirTemp", "Humidity", "WindSpeed",
]
CATEGORICAL = ["Compound"]


def at_offset(df: pd.DataFrame, col: str, offset: int) -> np.ndarray:
    """Value of `col` `offset` laps away (negative = past) in the same stint; NaN if absent."""
    keys = [*STINT_KEYS, "LapNumber"]
    lookup = df.set_index(keys)[col]
    wanted = pd.MultiIndex.from_frame(df[keys].assign(LapNumber=df["LapNumber"] + offset))
    return lookup.reindex(wanted).to_numpy()


def build_features(clean: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    df = clean.sort_values([*STINT_KEYS, "LapNumber"]).reset_index(drop=True)

    # --- pace state ---------------------------------------------------------
    past = np.column_stack([at_offset(df, "pace_fc", -k) for k in range(cfg.n_lags)])
    df["pace_ref"] = np.nanmean(past, axis=1)               # column 0 (this lap) is never NaN
    df["n_hist"] = np.isfinite(past).sum(axis=1)
    for k in range(cfg.n_lags):
        df[f"lag_delta_{k}"] = past[:, k] - df["pace_ref"]   # lag_delta_0 = latest lap vs. smoothed pace

    # --- tyre state ---------------------------------------------------------
    stint = df.groupby(STINT_KEYS)
    df["deg_so_far"] = df["pace_ref"] - stint["pace_fc"].cummin()   # slowdown since the stint's best lap
    df["stint_lap"] = df["LapNumber"] - stint["LapNumber"].transform("min")

    # --- track-normalised telemetry ----------------------------------------
    for col in RELATIVE_COLUMNS:
        if col in df:
            df[f"{col}_rel"] = df[col] - df.groupby("race_id")[col].transform("median")

    # --- targets ------------------------------------------------------------
    for h in range(1, cfg.horizon + 1):
        df[f"y_{h}"] = at_offset(df, "pace_fc", h) - df["pace_ref"]

    return df[df["n_hist"] >= cfg.min_history].reset_index(drop=True)


def feature_columns(df: pd.DataFrame, cfg: Config) -> tuple[list[str], list[str]]:
    """(numeric, categorical) model inputs actually present in `df`."""
    numeric = [
        *BASE_NUMERIC,
        *[f"lag_delta_{k}" for k in range(cfg.n_lags)],
        *[f"{c}_rel" for c in RELATIVE_COLUMNS],
    ]
    return [c for c in numeric if c in df.columns], list(CATEGORICAL)
