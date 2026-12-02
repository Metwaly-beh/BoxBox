"""FastF1 -> one tidy row per lap. The only module in Part 1 that touches the network.

``REQUIRED_RAW`` is the schema contract with the rest of the pipeline; ``synthetic.py``
and ``live.py`` emit the exact same columns so every downstream stage is source-agnostic.
"""
from __future__ import annotations

import logging
from collections.abc import Iterable

import numpy as np
import pandas as pd

from .config import Config
from .tables import parse_bool_series, read_table, write_table

log = logging.getLogger(__name__)

LAP_COLUMNS = [
    "Driver", "Team", "LapNumber", "Stint", "Compound", "TyreLife", "FreshTyre",
    "Position", "TrackStatus", "IsAccurate", "Deleted",
    "SpeedI1", "SpeedI2", "SpeedFL", "SpeedST",
]
TIMING_COLUMNS = ["LapTime", "Time", "PitInTime", "PitOutTime"]
WEATHER_COLUMNS = ["AirTemp", "Humidity", "Pressure", "Rainfall", "TrackTemp", "WindDirection", "WindSpeed"]
TELEMETRY_COLUMNS = ["full_throttle_frac", "brake_frac", "coast_frac"]

REQUIRED_RAW = [
    "race_id", "circuit", "Driver", "LapNumber", "Stint", "Compound", "TyreLife",
    "lap_time_s", "TrackStatus", "pit_in", "pit_out", "race_laps",
]


# --------------------------------------------------------------------------- #
# Pure transformations (unit-tested offline without network access)
# --------------------------------------------------------------------------- #
def _seconds(values: pd.Series) -> pd.Series:
    """Timedelta-like column -> float seconds (NaT becomes NaN)."""
    return pd.to_timedelta(values, errors="coerce").dt.total_seconds()


def to_tidy(laps: pd.DataFrame, meta: dict) -> pd.DataFrame:
    """FastF1 ``Laps`` -> plain DataFrame with float seconds and normalized boolean flags."""
    extra = [c for c in TELEMETRY_COLUMNS if c in laps.columns]
    df = pd.DataFrame(laps).reindex(columns=[*LAP_COLUMNS, *TIMING_COLUMNS, *extra]).copy()
    df["LapNumber"] = pd.to_numeric(df["LapNumber"], errors="coerce")
    df = df.dropna(subset=["LapNumber"]).reset_index(drop=True)
    if df.empty:
        df = df.drop(columns=TIMING_COLUMNS)
        return df.assign(
            **{c: np.nan for c in WEATHER_COLUMNS},
            lap_time_s=np.nan,
            t_end_s=np.nan,
            pit_in=False,
            pit_out=False,
            race_laps=0,
            **meta,
        )

    df["lap_time_s"] = _seconds(df["LapTime"])
    df["t_end_s"] = _seconds(df["Time"])
    df["pit_in"] = df["PitInTime"].notna()
    df["pit_out"] = df["PitOutTime"].notna()
    df = df.drop(columns=TIMING_COLUMNS)

    df["LapNumber"] = df["LapNumber"].astype(int)
    df["FreshTyre"] = parse_bool_series(df["FreshTyre"], default=None)
    for col in ("Stint", "TyreLife", "Position", "SpeedI1", "SpeedI2", "SpeedFL", "SpeedST"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["TrackStatus"] = (
        df["TrackStatus"].fillna("").astype(str).str.replace(r"\.0$", "", regex=True)
    )
    df["Deleted"] = parse_bool_series(df["Deleted"], default=False)
    df["IsAccurate"] = parse_bool_series(df["IsAccurate"], default=True)

    for key, value in meta.items():
        df[key] = value
    df["race_laps"] = int(df["LapNumber"].max())
    return df


def align_weather(df: pd.DataFrame, weather: pd.DataFrame | None) -> pd.DataFrame:
    """Attach the latest weather sample at or before the end of each lap (strictly causal).

    Laps with missing session time are preserved with NaN weather rather than dropped.
    """
    out = df.reset_index(drop=True).copy()
    for col in WEATHER_COLUMNS:
        out[col] = np.nan
    if weather is None or len(weather) == 0 or "Time" not in weather.columns:
        return out

    w = weather.reindex(columns=["Time", *WEATHER_COLUMNS]).copy()
    w["weather_t"] = _seconds(w.pop("Time"))
    for col in WEATHER_COLUMNS:
        if col == "Rainfall":
            w[col] = parse_bool_series(w[col], default=None)
        else:
            w[col] = pd.to_numeric(w[col], errors="coerce").astype(float)
    w = w.dropna(subset=["weather_t"]).sort_values("weather_t")
    if w.empty:
        return out

    valid = out["t_end_s"].notna()
    if not valid.any():
        return out

    # Carry original row index explicitly because merge_asof resets the index.
    left = out.loc[valid, ["t_end_s"]].assign(_row_idx=out.index[valid]).sort_values("t_end_s")
    merged = pd.merge_asof(left, w, left_on="t_end_s", right_on="weather_t", direction="backward")
    out.loc[merged["_row_idx"].to_numpy(), WEATHER_COLUMNS] = merged[WEATHER_COLUMNS].to_numpy()
    return out.sort_values(["Driver", "LapNumber"]).reset_index(drop=True)


def lap_telemetry(car_data: pd.DataFrame, laps: pd.DataFrame) -> pd.DataFrame:
    """Per-lap driving-style aggregates for one driver (aligned with ``laps.index``).

    - ``full_throttle_frac``: share of samples with throttle >= 98 %
    - ``brake_frac``: share of samples with brake applied
    - ``coast_frac``: share of samples with throttle < 5 % and no brake (lift & coast)
    """
    empty = pd.DataFrame(np.nan, index=laps.index, columns=TELEMETRY_COLUMNS)
    needed = {"SessionTime", "Throttle", "Brake"}
    if car_data is None or len(car_data) == 0 or not needed.issubset(car_data.columns):
        return empty
    if len(laps) == 0 or not {"LapStartTime", "Time"}.issubset(laps.columns):
        return empty

    t = _seconds(car_data["SessionTime"]).to_numpy(dtype=float)
    throttle = pd.to_numeric(car_data["Throttle"], errors="coerce").to_numpy(dtype=float)
    brake = parse_bool_series(car_data["Brake"], default=False).to_numpy(dtype=bool)
    ok = np.isfinite(t) & np.isfinite(throttle)
    t, throttle, brake = t[ok], throttle[ok], brake[ok]
    if len(t) == 0:
        return empty

    if not np.all(np.diff(t) >= 0):
        order = np.argsort(t, kind="mergesort")
        t, throttle, brake = t[order], throttle[order], brake[order]

    # Prefix sums give O(log N) per-lap aggregates without Python slicing overhead.
    ft_cs = np.concatenate(([0], np.cumsum(throttle >= 98.0, dtype=np.int64)))
    brk_cs = np.concatenate(([0], np.cumsum(brake, dtype=np.int64)))
    cst_cs = np.concatenate(([0], np.cumsum((throttle < 5.0) & ~brake, dtype=np.int64)))

    starts = _seconds(laps["LapStartTime"]).to_numpy(dtype=float)
    ends = _seconds(laps["Time"]).to_numpy(dtype=float)
    finite = np.isfinite(starts) & np.isfinite(ends)
    lo = np.searchsorted(t, np.where(finite, starts, 0.0))
    hi = np.searchsorted(t, np.where(finite, ends, 0.0))
    counts = np.where(finite, hi - lo, 0)
    usable = counts >= 10

    out = np.full((len(laps), 3), np.nan, dtype=float)
    if usable.any():
        u_lo, u_hi, u_n = lo[usable], hi[usable], counts[usable].astype(float)
        out[usable, 0] = (ft_cs[u_hi] - ft_cs[u_lo]) / u_n
        out[usable, 1] = (brk_cs[u_hi] - brk_cs[u_lo]) / u_n
        out[usable, 2] = (cst_cs[u_hi] - cst_cs[u_lo]) / u_n
    return pd.DataFrame(out, index=laps.index, columns=TELEMETRY_COLUMNS)


# --------------------------------------------------------------------------- #
# FastF1 I/O
# --------------------------------------------------------------------------- #
def _configure_cache(fastf1, cfg: Config) -> None:
    """Create the FastF1 cache folder and silence verbose library logs."""
    cfg.fastf1_cache.mkdir(parents=True, exist_ok=True)
    if hasattr(fastf1, "set_log_level"):
        fastf1.set_log_level("WARNING")
    if hasattr(fastf1.Cache, "configure"):
        try:
            fastf1.Cache.configure(cache_dir=str(cfg.fastf1_cache))
            return
        except TypeError:
            pass
    fastf1.Cache.enable_cache(str(cfg.fastf1_cache))


def load_race(year: int, rnd: int, with_telemetry: bool = False) -> pd.DataFrame:
    """Download a single Grand Prix via FastF1 and convert to the tidy raw schema."""
    import fastf1

    session = fastf1.get_session(year, rnd, "R")
    session.load(laps=True, telemetry=with_telemetry, weather=True, messages=False)

    try:
        laps = pd.DataFrame(session.laps).reset_index(drop=True)
    except Exception as exc:
        raise RuntimeError(f"FastF1 returned no lap timing for {year} round {rnd}") from exc
    if laps.empty:
        raise RuntimeError(f"FastF1 returned an empty lap table for {year} round {rnd}")

    if with_telemetry and "DriverNumber" in laps.columns:
        try:
            car_data = session.car_data
        except Exception:
            car_data = None
        if car_data:
            parts = [
                lap_telemetry(car_data[num], g)
                for num, g in laps.groupby("DriverNumber")
                if num in car_data
            ]
            if parts:
                laps = laps.join(pd.concat(parts))

    event = session.event if session.event is not None else {}
    event_name = event.get("EventName") if hasattr(event, "get") else None
    meta = {
        "race_id": f"{year}_{rnd:02d}",
        "circuit": str(event_name) if event_name and not pd.isna(event_name) else f"Round {rnd}",
        "year": year,
        "round": rnd,
    }
    try:
        weather = session.weather_data
    except Exception:
        weather = None
    return align_weather(to_tidy(laps, meta), weather)


def completed_rounds(year: int) -> list[int]:
    """Return completed Championship round numbers for ``year`` according to FastF1."""
    import fastf1

    schedule = fastf1.get_event_schedule(year, include_testing=False)
    dates = pd.to_datetime(schedule["EventDate"], errors="coerce")
    now = pd.Timestamp.now(tz=dates.dt.tz) if dates.dt.tz is not None else pd.Timestamp.now()
    round_nums = pd.to_numeric(schedule["RoundNumber"], errors="coerce").fillna(0).astype(int)
    played = schedule[dates.notna() & (dates <= now) & (round_nums > 0)]
    return round_nums.loc[played.index].tolist()


def ingest(
    cfg: Config,
    years: Iterable[int],
    with_telemetry: bool = False,
    max_races: int | None = None,
    source: str = "auto",
) -> pd.DataFrame:
    """Download (or reuse cached) real F1 races, write ``cfg.raw_path``, return raw table.

    Parameters
    ----------
    cfg : Config
        Pipeline configuration (controls cache & output directories).
    years : Iterable[int]
        Championship seasons to ingest (e.g. ``(2025, 2026)``).
    with_telemetry : bool
        Also aggregate throttle / brake / coast fractions from FastF1 car telemetry (slower).
    max_races : int | None
        Optional cap keeping the *most recent* ``max_races`` completed rounds across
        ``years`` (ideal for lightweight PCs or quick Colab runs).
    source : str
        ``"auto"`` (uses FastF1 when ``with_telemetry=True`` or ``F1_USERNAME`` is set,
        otherwise prefers zero-auth OpenF1 with FastF1 fallback), ``"fastf1"``, or ``"openf1"``.
    """
    import os

    src = source.strip().lower()
    if src not in ("auto", "fastf1", "openf1"):
        raise ValueError(f"unknown ingest source {source!r}; choose 'auto', 'fastf1', or 'openf1'")

    if src == "openf1" or (src == "auto" and not with_telemetry and not os.environ.get("F1_USERNAME")):
        from .live import ingest_openf1

        try:
            return ingest_openf1(cfg, years=years, max_races=max_races)
        except Exception as exc:
            if src == "openf1":
                raise
            log.warning("OpenF1 ingest unavailable (%s); trying FastF1", exc)

    import fastf1

    _configure_cache(fastf1, cfg)
    cfg.race_cache_dir.mkdir(parents=True, exist_ok=True)

    schedule_pairs: list[tuple[int, int]] = []
    failed: list[str] = []
    for year in sorted(set(int(y) for y in years)):
        try:
            rounds = completed_rounds(year)
        except Exception as exc:
            msg = f"{year} schedule: {exc}"
            log.warning("skipping %s", msg)
            failed.append(msg)
            continue
        log.info("%s: %d completed rounds in the schedule", year, len(rounds))
        schedule_pairs.extend((year, rnd) for rnd in rounds)

    if max_races is not None and len(schedule_pairs) > max_races:
        schedule_pairs = schedule_pairs[-max_races:]
        log.info("capped to the most recent %d rounds", len(schedule_pairs))

    frames: list[pd.DataFrame] = []
    suffix = "_tel" if with_telemetry else ""
    for year, rnd in schedule_pairs:
        cache = cfg.race_cache_dir / f"{year}_{rnd:02d}{suffix}.csv.gz"
        if cache.exists():
            try:
                cached = read_table(cache)
                if set(REQUIRED_RAW).issubset(cached.columns):
                    frames.append(cached)
                    continue
                log.warning("cache for %s round %s is incomplete; reloading", year, rnd)
            except Exception as exc:
                log.warning("cache for %s round %s is unreadable (%s); reloading", year, rnd, exc)

        try:
            race = load_race(year, rnd, with_telemetry)
        except Exception as exc:
            msg = f"{year} round {rnd}: {exc}"
            log.warning("skipping %s", msg)
            failed.append(msg)
            continue
        write_table(race, cache)
        frames.append(race)
        log.info("loaded %s round %s (%d laps)", year, rnd, len(race))

    if not frames:
        if src == "auto":
            from .live import ingest_openf1

            log.warning("FastF1 returned 0 races; falling back to OpenF1")
            return ingest_openf1(cfg, years=years, max_races=max_races)
        detail = "; ".join(failed[:5]) or "the schedule had no completed rounds"
        raise RuntimeError(f"no races could be loaded ({detail})")

    raw = pd.concat(frames, ignore_index=True)
    write_table(raw, cfg.raw_path)
    log.info(
        "raw table (FastF1): %d laps from %d races (%d rounds failed)",
        len(raw),
        raw["race_id"].nunique(),
        len(failed),
    )
    return raw
