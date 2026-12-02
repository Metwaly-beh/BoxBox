"""Live / latest & multi-race F1 feed via OpenF1 REST API with FastF1 fallback.

Converts live or completed Grand Prix telemetry from https://api.openf1.org/v1 into
the exact ``REQUIRED_RAW`` schema used by ``clean.py``, ``features.py``, and
``strategy.py`` — requiring zero API key or F1 account credentials.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd
import requests

from .config import Config
from .ingest import REQUIRED_RAW, align_weather
from .tables import read_table, write_table

log = logging.getLogger(__name__)

OPENF1_BASE = "https://api.openf1.org/v1"


def _openf1_get(
    endpoint: str,
    params: dict[str, Any] | None = None,
    timeout: float = 20.0,
    retries: int = 3,
) -> list[dict]:
    """Perform a rate-limit-aware JSON GET request against the public OpenF1 API."""
    url = f"{OPENF1_BASE}/{endpoint.lstrip('/')}"
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            resp = requests.get(url, params=params, timeout=timeout)
            if resp.status_code == 429:
                wait = 1.5 * (attempt + 1)
                log.debug("OpenF1 rate limited (429) on %s; retrying in %.1fs", endpoint, wait)
                time.sleep(wait)
                continue
            resp.raise_for_status()
            payload = resp.json()
            return payload if isinstance(payload, list) else []
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(1.0 * (attempt + 1))
    if last_exc is not None:
        raise last_exc
    return []


def list_openf1_races(years: Iterable[int] | None = None, limit: int | None = 10) -> pd.DataFrame:
    """List completed Grand Prix Race sessions available on OpenF1 (ordered chronologically)."""
    frames: list[pd.DataFrame] = []
    year_list = sorted(set(int(y) for y in years)) if years is not None else [None]
    for y in year_list:
        params: dict[str, Any] = {"session_type": "Race"}
        if y is not None:
            params["year"] = y
        rows = _openf1_get("sessions", params=params)
        if rows:
            frames.append(pd.DataFrame(rows))
        if len(year_list) > 1:
            time.sleep(0.25)

    if not frames:
        return pd.DataFrame(columns=["session_key", "year", "country_name", "circuit_short_name", "date_start"])

    df = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["session_key"])
    if "session_name" in df.columns:
        gp = df[df["session_name"].astype(str).str.lower() == "race"]
        if not gp.empty:
            df = gp
    if "date_start" in df.columns:
        df["date_start"] = pd.to_datetime(df["date_start"], errors="coerce", utc=True)
        now = pd.Timestamp.now(tz="UTC")
        df = df[df["date_start"].notna() & (df["date_start"] <= now)].sort_values("date_start")

    keep = [c for c in ("session_key", "year", "country_name", "circuit_short_name", "date_start") if c in df.columns]
    df = df[keep].reset_index(drop=True)
    return df.tail(limit).reset_index(drop=True) if limit is not None else df


def _race_control_status_by_lap(race_control: list[dict] | None) -> dict[int, str]:
    """Map race-control safety-car / VSC / red / track-yellow flags to FastF1 TrackStatus codes."""
    if not race_control:
        return {}
    status_by_lap: dict[int, str] = {}
    for msg in race_control:
        lap = msg.get("lap_number")
        if lap is None:
            continue
        lap_i = int(lap)
        cat = str(msg.get("category") or "").lower()
        flag = str(msg.get("flag") or "").upper()
        text = str(msg.get("message") or "").upper()
        scope = str(msg.get("scope") or "").lower()

        if "RED" in flag or "RED FLAG" in text:
            status_by_lap[lap_i] = "5"
        elif "VIRTUAL SAFETY CAR" in text or "VSC" in text:
            status_by_lap.setdefault(lap_i, "6")
        elif cat == "safetycar" or "SAFETY CAR" in text:
            status_by_lap.setdefault(lap_i, "4")
        elif "YELLOW" in flag and scope in ("track", ""):
            status_by_lap.setdefault(lap_i, "2")
    return status_by_lap


def openf1_to_raw(
    session_meta: dict[str, Any],
    laps: list[dict],
    stints: list[dict],
    pits: list[dict],
    drivers: list[dict],
    weather: list[dict],
    race_control: list[dict] | None = None,
) -> pd.DataFrame:
    """Pure converter: OpenF1 JSON payloads -> PitWindow ``REQUIRED_RAW`` DataFrame."""
    if not laps:
        raise ValueError("OpenF1 returned zero laps for this session")

    ldf = pd.DataFrame(laps)
    ldf["LapNumber"] = pd.to_numeric(ldf.get("lap_number"), errors="coerce")
    ldf = ldf.dropna(subset=["LapNumber"]).copy()
    ldf["LapNumber"] = ldf["LapNumber"].astype(int)
    ldf["driver_number"] = pd.to_numeric(ldf.get("driver_number"), errors="coerce").astype("Int64")

    drv_map: dict[int, tuple[str, str]] = {}
    for d in drivers:
        num = d.get("driver_number")
        if num is not None:
            drv_map[int(num)] = (
                str(d.get("name_acronym") or num),
                str(d.get("team_name") or "Unknown"),
            )
    ldf["Driver"] = ldf["driver_number"].map(
        lambda n: drv_map.get(int(n), (str(n), "Unknown"))[0] if pd.notna(n) else "UNK"
    )
    ldf["Team"] = ldf["driver_number"].map(
        lambda n: drv_map.get(int(n), (str(n), "Unknown"))[1] if pd.notna(n) else "Unknown"
    )

    ldf["lap_time_s"] = pd.to_numeric(ldf.get("lap_duration"), errors="coerce")
    date_start = pd.to_datetime(ldf.get("date_start"), errors="coerce", utc=True)
    t0 = date_start.min()
    if pd.notna(t0):
        ldf["t_end_s"] = (date_start - t0).dt.total_seconds() + ldf["lap_time_s"].fillna(0.0)
    else:
        ldf["t_end_s"] = np.nan

    pit_in_keys: set[tuple[int, int]] = set()
    for p in pits:
        dn, ln = p.get("driver_number"), p.get("lap_number")
        if dn is not None and ln is not None:
            pit_in_keys.add((int(dn), int(ln)))
    ldf["pit_in"] = [
        (int(dn), int(ln)) in pit_in_keys if pd.notna(dn) else False
        for dn, ln in zip(ldf["driver_number"], ldf["LapNumber"])
    ]
    pit_out_col = ldf.get("is_pit_out_lap")
    if pit_out_col is not None:
        ldf["pit_out"] = pit_out_col.fillna(False).astype(bool)
    else:
        ldf["pit_out"] = [
            (int(dn), int(ln) - 1) in pit_in_keys if pd.notna(dn) else False
            for dn, ln in zip(ldf["driver_number"], ldf["LapNumber"])
        ]

    ldf["Stint"] = np.nan
    ldf["Compound"] = ""
    ldf["TyreLife"] = np.nan
    ldf["FreshTyre"] = np.nan
    for st in stints:
        dn = st.get("driver_number")
        s_lo, s_hi = st.get("lap_start"), st.get("lap_end")
        if dn is None or s_lo is None:
            continue
        s_lo = int(s_lo)
        s_hi = int(s_hi) if s_hi is not None else int(ldf["LapNumber"].max())
        mask = (ldf["driver_number"] == int(dn)) & (ldf["LapNumber"] >= s_lo) & (ldf["LapNumber"] <= s_hi)
        if not mask.any():
            continue
        age_start = float(st.get("tyre_age_at_start") or 0.0)
        ldf.loc[mask, "Stint"] = float(st.get("stint_number") or 1.0)
        ldf.loc[mask, "Compound"] = str(st.get("compound") or "").upper()
        ldf.loc[mask, "TyreLife"] = age_start + (ldf.loc[mask, "LapNumber"] - s_lo + 1.0)
        ldf.loc[mask, "FreshTyre"] = 1.0 if age_start == 0.0 else 0.0

    ldf["SpeedI1"] = pd.to_numeric(ldf.get("i1_speed"), errors="coerce")
    ldf["SpeedI2"] = pd.to_numeric(ldf.get("i2_speed"), errors="coerce")
    ldf["SpeedST"] = pd.to_numeric(ldf.get("st_speed"), errors="coerce")
    ldf["SpeedFL"] = np.nan

    ldf["Position"] = ldf.groupby("LapNumber")["t_end_s"].rank(method="first")
    rc_status = _race_control_status_by_lap(race_control)
    ldf["TrackStatus"] = ldf["LapNumber"].map(lambda ln: rc_status.get(int(ln), "1"))
    ldf["IsAccurate"] = ldf["lap_time_s"].notna() & ~ldf["pit_in"] & ~ldf["pit_out"]
    ldf["Deleted"] = False

    year = int(session_meta.get("year") or pd.Timestamp.now().year)
    skey = session_meta.get("session_key", "latest")
    circuit = str(session_meta.get("circuit_short_name") or session_meta.get("country_name") or f"Session {skey}")
    race_laps = int(ldf["LapNumber"].max())

    keep = [
        "Driver", "Team", "LapNumber", "Stint", "Compound", "TyreLife", "FreshTyre",
        "Position", "TrackStatus", "IsAccurate", "Deleted",
        "SpeedI1", "SpeedI2", "SpeedFL", "SpeedST",
        "lap_time_s", "t_end_s", "pit_in", "pit_out",
    ]
    out = ldf[keep].copy()
    out["race_id"] = f"{year}_{skey}"
    out["circuit"] = circuit
    out["year"] = year
    out["round"] = int(session_meta.get("round") or 0)
    out["race_laps"] = race_laps

    wdf = None
    if weather and pd.notna(t0):
        w = pd.DataFrame(weather)
        w_dt = pd.to_datetime(w.get("date"), errors="coerce", utc=True)
        wdf = pd.DataFrame({
            "Time": pd.to_timedelta((w_dt - t0).dt.total_seconds(), unit="s"),
            "AirTemp": w.get("air_temperature"),
            "Humidity": w.get("humidity"),
            "Pressure": w.get("pressure"),
            "Rainfall": w.get("rainfall"),
            "TrackTemp": w.get("track_temperature"),
            "WindDirection": w.get("wind_direction"),
            "WindSpeed": w.get("wind_speed"),
        })
    out = align_weather(out, wdf)
    missing = set(REQUIRED_RAW) - set(out.columns)
    if missing:
        raise RuntimeError(f"OpenF1 conversion missing required columns: {sorted(missing)}")
    return out


def fetch_openf1_race(
    session_key: int | str = "latest",
    meta: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Download a live or recently completed race from the OpenF1 REST API."""
    if session_key == "latest":
        recent = list_openf1_races(limit=5)
        if recent.empty:
            raise RuntimeError("OpenF1 returned no recent Race sessions")
        meta = recent.iloc[-1].to_dict()
        skey = int(meta["session_key"])
    else:
        skey = int(session_key)
        if meta is None:
            sessions = _openf1_get("sessions", {"session_key": skey})
            meta = sessions[0] if sessions else {"session_key": skey}

    log.info("Fetching OpenF1 session_key=%s (%s %s)", skey, meta.get("year", ""), meta.get("circuit_short_name", "?"))
    laps = _openf1_get("laps", {"session_key": skey})
    stints = _openf1_get("stints", {"session_key": skey})
    pits = _openf1_get("pit", {"session_key": skey})
    drivers = _openf1_get("drivers", {"session_key": skey})
    try:
        weather = _openf1_get("weather", {"session_key": skey})
    except Exception:
        weather = []
    try:
        race_control = _openf1_get("race_control", {"session_key": skey})
    except Exception:
        race_control = []

    raw = openf1_to_raw(meta, laps, stints, pits, drivers, weather, race_control)
    return raw, meta


def ingest_openf1(
    cfg: Config,
    years: Iterable[int] | None = None,
    max_races: int | None = 10,
    min_laps_per_race: int = 250,
) -> pd.DataFrame:
    """Download (and cache per race) completed F1 Grands Prix from OpenF1, writing ``cfg.raw_path``."""
    cfg.race_cache_dir.mkdir(parents=True, exist_ok=True)
    sessions = list_openf1_races(years=years, limit=None)
    if sessions.empty:
        raise RuntimeError(f"OpenF1 returned no completed Race sessions for years={years}")

    # Iterate from most recent backwards when max_races is set so phantom/empty sessions do not waste slots.
    candidates = sessions.iloc[::-1].to_dict(orient="records") if max_races is not None else sessions.to_dict(orient="records")
    frames: list[pd.DataFrame] = []
    failed: list[str] = []

    for meta in candidates:
        if max_races is not None and len(frames) >= max_races:
            break
        skey = int(meta["session_key"])
        year = int(meta.get("year") or 0)
        cache = cfg.race_cache_dir / f"openf1_{year}_{skey}.csv.gz"

        if cache.exists():
            try:
                cached = read_table(cache)
                if set(REQUIRED_RAW).issubset(cached.columns) and len(cached) >= min_laps_per_race:
                    frames.append(cached)
                    continue
            except Exception as exc:
                log.warning("OpenF1 cache %s unreadable (%s); reloading", cache.name, exc)

        try:
            race, _ = fetch_openf1_race(skey, meta=meta)
            if len(race) < min_laps_per_race or race["Compound"].isin(("SOFT", "MEDIUM", "HARD")).sum() < 100:
                log.info("skipping OpenF1 session %s (%s): insufficient dry laps (%d)", skey, meta.get("circuit_short_name"), len(race))
                continue
            write_table(race, cache)
            frames.append(race)
            log.info("loaded OpenF1 %s %s (%d laps)", year, meta.get("circuit_short_name"), len(race))
            time.sleep(0.3)
        except Exception as exc:
            msg = f"OpenF1 {year} session {skey}: {exc}"
            log.warning("skipping %s", msg)
            failed.append(msg)

    if not frames:
        detail = "; ".join(failed[:5]) or "no usable dry races found"
        raise RuntimeError(f"no OpenF1 races could be loaded ({detail})")

    # Keep chronological ordering in final raw table.
    raw = pd.concat(reversed(frames) if max_races is not None else frames, ignore_index=True)
    write_table(raw, cfg.raw_path)
    log.info(
        "raw table (OpenF1): %d laps from %d races (%d skipped/failed)",
        len(raw),
        raw["race_id"].nunique(),
        len(failed),
    )
    return raw


def fetch_latest_race(
    cfg: Config,
    prefer_openf1: bool = True,
    with_telemetry: bool = False,
) -> tuple[pd.DataFrame, str]:
    """Fetch the most recent real F1 Grand Prix (OpenF1 live API first, FastF1 fallback)."""
    if prefer_openf1:
        try:
            raw, meta = fetch_openf1_race("latest")
            label = f"OpenF1 ({meta.get('year', '')} {meta.get('circuit_short_name', 'Latest GP')})"
            write_table(raw, cfg.race_cache_dir / f"openf1_{raw['race_id'].iloc[0]}.csv.gz")
            return raw, label
        except Exception as exc:
            log.warning("OpenF1 latest-race fetch failed (%s); falling back to FastF1", exc)

    from .ingest import _configure_cache, completed_rounds, load_race
    import fastf1

    _configure_cache(fastf1, cfg)
    now_year = pd.Timestamp.now().year
    for year in (now_year, now_year - 1, now_year - 2):
        try:
            rounds = completed_rounds(year)
        except Exception:
            continue
        for rnd in reversed(rounds):
            try:
                raw = load_race(year, rnd, with_telemetry=with_telemetry)
                label = f"FastF1 ({year} Round {rnd}: {raw['circuit'].iloc[0]})"
                return raw, label
            except Exception as exc:
                log.warning("FastF1 %s round %s unavailable: %s", year, rnd, exc)
    raise RuntimeError("Could not load a latest F1 race from either OpenF1 or FastF1")
