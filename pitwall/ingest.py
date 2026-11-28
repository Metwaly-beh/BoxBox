"""FastF1 -> one tidy row per lap.  The only module that touches the network.

`RAW_COLUMNS` below is the contract with the rest of the pipeline;
`synthetic.py` produces the same schema so everything downstream can run offline.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .config import Config
from .tables import read_table, write_table

log = logging.getLogger(__name__)

LAP_COLUMNS = [
    "Driver", "Team", "LapNumber", "Stint", "Compound", "TyreLife", "FreshTyre",
    "Position", "TrackStatus", "IsAccurate", "Deleted",
    "SpeedI1", "SpeedI2", "SpeedFL", "SpeedST",           # speed-trap readings
]
TIMING_COLUMNS = ["LapTime", "Time", "PitInTime", "PitOutTime"]
WEATHER_COLUMNS = ["AirTemp", "Humidity", "Pressure", "Rainfall", "TrackTemp", "WindDirection", "WindSpeed"]
TELEMETRY_COLUMNS = ["full_throttle_frac", "brake_frac", "coast_frac"]   # optional, from car data


# --------------------------------------------------------------------------- #
# Pure transformations (unit-tested without network access)
# --------------------------------------------------------------------------- #
def to_tidy(laps: pd.DataFrame, meta: dict) -> pd.DataFrame:
    """FastF1 `Laps` -> plain frame with float seconds and boolean flags."""
    extra = [c for c in TELEMETRY_COLUMNS if c in laps.columns]
    df = pd.DataFrame(laps).reindex(columns=[*LAP_COLUMNS, *TIMING_COLUMNS, *extra])
    df = df.dropna(subset=["LapNumber"]).copy()

    df["lap_time_s"] = df["LapTime"].dt.total_seconds()
    df["t_end_s"] = df["Time"].dt.total_seconds()          # session time at end of lap
    df["pit_in"] = df["PitInTime"].notna()
    df["pit_out"] = df["PitOutTime"].notna()
    df = df.drop(columns=TIMING_COLUMNS)

    df["LapNumber"] = df["LapNumber"].astype(int)
    df["FreshTyre"] = pd.to_numeric(df["FreshTyre"], errors="coerce")
    df["TrackStatus"] = df["TrackStatus"].astype(str)
    df["Deleted"] = df["Deleted"].eq(True)                  # NaN (unknown) -> not deleted
    df["IsAccurate"] = df["IsAccurate"].ne(False)           # NaN (unknown) -> accurate

    for key, value in meta.items():
        df[key] = value
    df["race_laps"] = int(df["LapNumber"].max())
    return df


def align_weather(df: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """Attach the latest weather sample at or before the end of each lap.

    Looking backwards only means a live system could have used the same value.
    """
    if weather is None or len(weather) == 0:
        return df.assign(**{c: np.nan for c in WEATHER_COLUMNS})

    w = weather.reindex(columns=["Time", *WEATHER_COLUMNS]).copy()
    w["weather_t"] = w.pop("Time").dt.total_seconds()
    w["Rainfall"] = w["Rainfall"].astype(float)
    w = w.dropna(subset=["weather_t"]).sort_values("weather_t")

    left = df.dropna(subset=["t_end_s"]).sort_values("t_end_s")
    out = pd.merge_asof(left, w, left_on="t_end_s", right_on="weather_t", direction="backward")
    return out.drop(columns="weather_t").sort_values(["Driver", "LapNumber"]).reset_index(drop=True)


def lap_telemetry(car_data: pd.DataFrame, laps: pd.DataFrame) -> pd.DataFrame:
    """Per-lap driving-style aggregates for one driver (same index as `laps`).

    full_throttle_frac : share of samples with throttle >= 98 %
    brake_frac         : share of samples with the brake applied
    coast_frac         : share of samples with neither throttle nor brake (lift & coast)
    """
    t = car_data["SessionTime"].dt.total_seconds().to_numpy()
    throttle = car_data["Throttle"].to_numpy(dtype=float)
    brake = car_data["Brake"].to_numpy(dtype=bool)

    lo = np.searchsorted(t, laps["LapStartTime"].dt.total_seconds().to_numpy())
    hi = np.searchsorted(t, laps["Time"].dt.total_seconds().to_numpy())

    rows = []
    for a, b in zip(lo, hi):
        if b - a < 10:                                     # lap not covered by telemetry
            rows.append((np.nan, np.nan, np.nan))
            continue
        thr, brk = throttle[a:b], brake[a:b]
        rows.append(((thr >= 98).mean(), brk.mean(), ((thr < 5) & ~brk).mean()))
    return pd.DataFrame(rows, index=laps.index, columns=TELEMETRY_COLUMNS)


# --------------------------------------------------------------------------- #
# FastF1 I/O
# --------------------------------------------------------------------------- #
def load_race(year: int, rnd: int, with_telemetry: bool = False) -> pd.DataFrame:
    import fastf1  # imported lazily so the rest of the package works without it

    session = fastf1.get_session(year, rnd, "R")
    session.load(laps=True, telemetry=with_telemetry, weather=True, messages=False)

    laps = pd.DataFrame(session.laps)
    if with_telemetry:
        parts = [
            lap_telemetry(session.car_data[num], g)
            for num, g in laps.groupby("DriverNumber")
            if num in session.car_data
        ]
        if parts:
            laps = laps.join(pd.concat(parts))

    meta = {
        "race_id": f"{year}_{rnd:02d}",
        "circuit": str(session.event["EventName"]),
        "year": year,
        "round": rnd,
    }
    return align_weather(to_tidy(laps, meta), session.weather_data)


def ingest(cfg: Config, years: tuple[int, ...], with_telemetry: bool = False) -> pd.DataFrame:
    """Download (or reuse cached) races, write `cfg.raw_path`, return the raw table."""
    import fastf1

    cfg.fastf1_cache.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cfg.fastf1_cache))

    frames = []
    for year in years:
        schedule = fastf1.get_event_schedule(year, include_testing=False)
        played = schedule[schedule["EventDate"] < pd.Timestamp.now()]
        for rnd in played["RoundNumber"].astype(int):
            suffix = "_tel" if with_telemetry else ""
            cache = cfg.race_cache_dir / f"{year}_{rnd:02d}{suffix}.csv.gz"
            if cache.exists():
                frames.append(read_table(cache))
                continue
            try:
                race = load_race(year, rnd, with_telemetry)
            except Exception as exc:                        # one bad round must not kill the run
                log.warning("skipping %s round %s: %s", year, rnd, exc)
                continue
            write_table(race, cache)
            frames.append(race)
            log.info("loaded %s round %s (%d laps)", year, rnd, len(race))

    raw = pd.concat(frames, ignore_index=True)
    write_table(raw, cfg.raw_path)
    return raw
