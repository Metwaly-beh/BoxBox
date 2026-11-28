"""Raw laps -> clean, fuel-corrected laps.

Every filter is a named rule, and the number of laps each one removes is returned
as a report, so the cleaning is auditable rather than a black box.
"""
from __future__ import annotations

import pandas as pd

from .config import DRY_COMPOUNDS, Config

STINT_KEYS = ["race_id", "Driver", "Stint"]


def add_fuel_correction(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """`pace_fc` = lap time with the fuel penalty removed (i.e. pace at an empty tank).

    Fuel is assumed to burn linearly, so the car is lighter every lap and the raw
    lap time improves by ~`fuel_effect_s_per_kg * start_fuel / race_laps` per lap.
    Removing that trend leaves tyre wear, track evolution and noise.
    """
    out = df.copy()
    out["fuel_kg"] = cfg.start_fuel_kg * (out["race_laps"] - out["LapNumber"] + 1) / out["race_laps"]
    out["pace_fc"] = out["lap_time_s"] - cfg.fuel_effect_s_per_kg * out["fuel_kg"]
    return out


def _local_outliers(df: pd.DataFrame, window: int, sigma: float) -> pd.Series:
    """Laps far from the rolling median of their own stint (robust z-score, per race)."""
    trend = df.groupby(STINT_KEYS)["pace_fc"].transform(
        lambda s: s.rolling(window, center=True, min_periods=3).median()
    )
    resid = df["pace_fc"] - trend
    mad = resid.groupby(df["race_id"]).transform(lambda r: (r - r.median()).abs().median())
    return resid.abs() > sigma * 1.4826 * mad


def clean_laps(raw: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply all filters. Returns (clean laps, filter report)."""
    df = raw.copy()
    report: list[dict] = []

    def drop(rule: str, bad: pd.Series) -> None:
        nonlocal df
        report.append({"rule": rule, "dropped": int(bad.sum())})
        df = df.loc[~bad]

    # 1. laps that are not a representative, timed, green-flag, dry racing lap
    drop("missing time / stint / tyre age",
         df["lap_time_s"].isna() | df["Stint"].isna() | df["TyreLife"].isna())
    drop("deleted by race control", df["Deleted"])
    drop("in-lap or out-lap", df["pit_in"] | df["pit_out"])
    drop("lap 1 (standing start)", df["LapNumber"] == 1)
    drop("not green flag (yellow / SC / VSC / red)", df["TrackStatus"] != "1")
    drop("non-dry compound", ~df["Compound"].isin(DRY_COMPOUNDS))
    drop("rain", df["Rainfall"].fillna(0) > 0)
    drop("timing flagged inaccurate (anything left)", ~df["IsAccurate"])

    df = df.assign(Stint=df["Stint"].astype(int))
    df = add_fuel_correction(df, cfg).sort_values([*STINT_KEYS, "LapNumber"])

    # 2. statistical outliers on the fuel-corrected pace
    race_median = df.groupby("race_id")["pace_fc"].transform("median")
    drop(f"slower than {cfg.slow_lap_ratio:.0%} of race median", df["pace_fc"] > cfg.slow_lap_ratio * race_median)
    drop("local outlier (robust z-score)", _local_outliers(df, cfg.outlier_window, cfg.outlier_sigma))

    return df.reset_index(drop=True), pd.DataFrame(report)
