"""Clean laps -> supervised dataset: one row per lap, 5 future-pace targets.

Target design
-------------
Absolute pace differs by circuit (80 s vs 100 s), car, and driver, which would swamp
the tyre-degradation signal. Every target is therefore expressed *relative to the
driver's current smoothed pace*:

    pace_ref = mean fuel-corrected pace of the last ``n_lags`` laps
    y_h      = pace_fc(t + h) - pace_ref          for h = 1..horizon

A forecast in seconds is ``pace_ref + y_hat_h`` and its error in seconds is identical.
Targets only look at laps of the *same stint*, so a pit stop never leaks into them.
Track-relative telemetry uses a strictly *causal* running median (laps <= current lap)
so future laps never leak backwards and live inference matches offline training.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .clean import STINT_KEYS
from .config import Config

RELATIVE_COLUMNS = [
    "SpeedI1", "SpeedI2", "SpeedFL", "SpeedST",
    "full_throttle_frac", "brake_frac", "coast_frac",
]

BASE_NUMERIC = [
    "TyreLife", "stint_lap", "FreshTyre", "fuel_kg", "deg_so_far", "pace_slope",
    "n_hist", "Position", "TrackTemp", "AirTemp", "Humidity", "WindSpeed",
]
CATEGORICAL = ["Compound"]


def _lookup_series(df: pd.DataFrame, col: str) -> pd.Series:
    """Build a deduplicated MultiIndex lookup Series keyed by (race_id, Driver, Stint, LapNumber)."""
    keys = [*STINT_KEYS, "LapNumber"]
    return df.drop_duplicates(keys, keep="last").set_index(keys)[col]


def _reindex_offset(df: pd.DataFrame, lookup: pd.Series, offset: int) -> np.ndarray:
    """Look up ``lookup`` at ``LapNumber + offset`` within the same stint."""
    keys = [*STINT_KEYS, "LapNumber"]
    wanted = pd.MultiIndex.from_frame(df[keys].assign(LapNumber=df["LapNumber"] + offset))
    return lookup.reindex(wanted).to_numpy(dtype=float)


def at_offset(df: pd.DataFrame, col: str, offset: int) -> np.ndarray:
    """Value of ``col`` ``offset`` laps away (negative = past) in the same stint; NaN if absent."""
    return _reindex_offset(df, _lookup_series(df, col), offset)


def _causal_race_median(df: pd.DataFrame, col: str) -> np.ndarray:
    """Strictly causal per-race median up to and including each row's LapNumber.

    All drivers on lap L see the exact same reference median computed exclusively
    from laps <= L in the same race (zero future leakage, live-race compatible).
    """
    vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
    work = pd.DataFrame(
        {
            "race_id": df["race_id"].to_numpy(),
            "LapNumber": df["LapNumber"].to_numpy(),
            "val": vals,
        },
        index=df.index,
    )
    order = work.sort_values(["race_id", "LapNumber"], kind="mergesort")
    exp_med = (
        order.groupby("race_id", sort=False)["val"]
        .expanding(min_periods=1)
        .median()
        .reset_index(level=0, drop=True)
    )
    lap_ref = (
        pd.DataFrame({"race_id": order["race_id"], "LapNumber": order["LapNumber"], "med": exp_med})
        .groupby(["race_id", "LapNumber"], sort=False)["med"]
        .last()
    )
    keys = pd.MultiIndex.from_arrays([df["race_id"].to_numpy(), df["LapNumber"].to_numpy()])
    return lap_ref.reindex(keys).to_numpy(dtype=float)


def build_features(clean: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Construct causal pace/tyre/telemetry features and 5-lap same-stint targets."""
    df = clean.sort_values([*STINT_KEYS, "LapNumber"]).reset_index(drop=True)
    if df.empty:
        return df

    # Pre-index pace_fc once instead of re-indexing on every lag/horizon lookup.
    pace_lookup = _lookup_series(df, "pace_fc")

    # --- pace state --------------------------------------------------------
    past = np.column_stack([_reindex_offset(df, pace_lookup, -k) for k in range(cfg.n_lags)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        df["pace_ref"] = np.nanmean(past, axis=1)
    df["n_hist"] = np.isfinite(past).sum(axis=1)
    for k in range(cfg.n_lags):
        df[f"lag_delta_{k}"] = past[:, k] - df["pace_ref"]

    # Local pace slope across the history window (s/lap; positive = degrading).
    slope = np.zeros(len(df), dtype=float)
    for k in range(cfg.n_lags - 1, 0, -1):
        valid = np.isfinite(past[:, 0]) & np.isfinite(past[:, k]) & (slope == 0.0)
        slope[valid] = (past[valid, 0] - past[valid, k]) / float(k)
    df["pace_slope"] = slope

    # --- tyre state --------------------------------------------------------
    stint = df.groupby(STINT_KEYS, sort=False)
    df["deg_so_far"] = df["pace_ref"] - stint["pace_fc"].cummin()
    df["stint_lap"] = df["LapNumber"] - stint["LapNumber"].transform("min")

    # --- causal track-normalised telemetry ---------------------------------
    for col in RELATIVE_COLUMNS:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
            df[f"{col}_rel"] = vals - _causal_race_median(df, col)

    # --- targets (strictly within the same stint) --------------------------
    for h in range(1, cfg.horizon + 1):
        df[f"y_{h}"] = _reindex_offset(df, pace_lookup, h) - df["pace_ref"]

    return df[df["n_hist"] >= cfg.min_history].reset_index(drop=True)


def feature_columns(df: pd.DataFrame, cfg: Config) -> tuple[list[str], list[str]]:
    """Return ``(numeric, categorical)`` model input columns actually present in ``df``."""
    numeric = [
        *BASE_NUMERIC,
        *[f"lag_delta_{k}" for k in range(cfg.n_lags)],
        *[f"{c}_rel" for c in RELATIVE_COLUMNS],
    ]
    return (
        [c for c in numeric if c in df.columns],
        [c for c in CATEGORICAL if c in df.columns],
    )


class TabularPreprocessor(BaseEstimator, TransformerMixin):
    """Shared train-only preprocessor (median imputation + optional scaling + one-hot).

    Shared across Person 1 (Ridge, XGBoost) and Person 2 (NumPy MLP, 1D-CNN, GRU)
    so every model sees identically prepared features with zero train/val/test leakage.
    """

    def __init__(self, numeric: list[str], categorical: list[str], scale: bool = True):
        self.numeric = numeric
        self.categorical = categorical
        self.scale = scale

    def fit(self, X: pd.DataFrame, y=None) -> "TabularPreprocessor":
        num_steps: list = [SimpleImputer(strategy="median", keep_empty_features=True)]
        if self.scale:
            num_steps.append(StandardScaler())
        transformers = []
        if self.numeric:
            transformers.append(("num", make_pipeline(*num_steps), self.numeric))
        if self.categorical:
            transformers.append(
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), self.categorical)
            )
        self._ct = ColumnTransformer(transformers)
        self._ct.fit(X)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        arr = np.asarray(self._ct.transform(X), dtype=np.float64)
        return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    def get_feature_names_out(self) -> np.ndarray:
        return np.asarray([n.split("__", 1)[-1] for n in self._ct.get_feature_names_out()])
