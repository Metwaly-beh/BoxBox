"""Raw laps -> clean, fuel-corrected laps.

Every filter is a named rule and its drop count is recorded in a report table so
cleaning is fully auditable rather than a black box.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DRY_COMPOUNDS, Config
from .tables import parse_bool_series

STINT_KEYS = ["race_id", "Driver", "Stint"]


def add_fuel_correction(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Compute ``fuel_kg`` and ``pace_fc`` (lap time with fuel-load penalty removed).

    Fuel burns linearly from ``cfg.start_fuel_kg`` to 0 across ``race_laps``, so
    subtracting ``fuel_effect_s_per_kg * fuel_kg`` isolates tyre wear, track
    evolution, and lap-to-lap noise.
    """
    out = df.copy()
    race_laps = pd.to_numeric(out["race_laps"], errors="coerce").replace(0, np.nan)
    lap_num = pd.to_numeric(out["LapNumber"], errors="coerce")
    out["fuel_kg"] = np.clip(cfg.start_fuel_kg * (race_laps - lap_num + 1.0) / race_laps, 0.0, None)
    out["pace_fc"] = out["lap_time_s"] - cfg.fuel_effect_s_per_kg * out["fuel_kg"]
    return out


def _local_outliers(df: pd.DataFrame, window: int, sigma: float) -> pd.Series:
    """Flag laps far from the rolling median of their own stint (vectorized robust z-score)."""
    trend = (
        df.groupby(STINT_KEYS, sort=False)["pace_fc"]
        .rolling(window, center=True, min_periods=3)
        .median()
        .reset_index(level=list(range(len(STINT_KEYS))), drop=True)
        .reindex(df.index)
    )
    resid = df["pace_fc"] - trend
    race_med = resid.groupby(df["race_id"], sort=False).transform("median")
    mad = (resid - race_med).abs().groupby(df["race_id"], sort=False).transform("median")
    scale = 1.4826 * mad
    # Guard against degenerate zero-MAD races.
    return (resid.abs() > sigma * scale) & (scale > 1e-9)


def clean_laps(raw: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply all named filters in order. Returns ``(clean_laps, filter_report)``."""
    df = raw.reset_index(drop=True).copy()
    report: list[dict[str, object]] = []

    def drop(rule: str, bad: pd.Series) -> None:
        nonlocal df
        mask = bad.reindex(df.index, fill_value=False).astype(bool)
        report.append({"rule": rule, "dropped": int(mask.sum())})
        df = df.loc[~mask]

    rain = parse_bool_series(df["Rainfall"], False) if "Rainfall" in df.columns else pd.Series(False, index=df.index)
    deleted = parse_bool_series(df["Deleted"], False) if "Deleted" in df.columns else pd.Series(False, index=df.index)
    accurate = parse_bool_series(df["IsAccurate"], True) if "IsAccurate" in df.columns else pd.Series(True, index=df.index)
    pit_in = parse_bool_series(df["pit_in"], False)
    pit_out = parse_bool_series(df["pit_out"], False)

    # 1. Domain validity rules: keep representative, timed, green-flag, dry racing laps.
    drop(
        "missing time / stint / tyre age",
        df["lap_time_s"].isna() | df["Stint"].isna() | df["TyreLife"].isna(),
    )
    drop("deleted by race control", deleted)
    drop("in-lap or out-lap", pit_in | pit_out)
    drop("lap 1 (standing start)", df["LapNumber"] == 1)
    drop("not green flag (yellow / SC / VSC / red)", df["TrackStatus"].astype(str) != "1")
    drop("non-dry compound", ~df["Compound"].isin(DRY_COMPOUNDS))
    drop("rain", rain)
    drop("timing flagged inaccurate (anything left)", ~accurate)

    if df.empty:
        return df.reset_index(drop=True), pd.DataFrame(report)

    df = df.assign(Stint=df["Stint"].astype(int))
    df = add_fuel_correction(df, cfg).sort_values([*STINT_KEYS, "LapNumber"]).reset_index(drop=True)

    # 2. Statistical outlier filters on fuel-corrected pace.
    race_median = df.groupby("race_id", sort=False)["pace_fc"].transform("median")
    drop(
        f"slower than {cfg.slow_lap_ratio:.0%} of race median",
        df["pace_fc"] > cfg.slow_lap_ratio * race_median,
    )
    drop("local outlier (robust z-score)", _local_outliers(df, cfg.outlier_window, cfg.outlier_sigma))

    return df.reset_index(drop=True), pd.DataFrame(report)
