"""Track-specific pit-lane time loss, measured from green-flag race stops.

Loss of one stop = (in-lap + out-lap) - 2 x the driver's nearby green-flag pace.
Stops under yellow / SC / VSC are excluded because the field is slow and stops are "cheap".
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config
from .tables import parse_bool_series

STOP_COLUMNS = ["race_id", "circuit", "Driver", "LapNumber", "pit_loss_s"]
_REQUIRED_COLS = {"race_id", "circuit", "Driver", "LapNumber", "TrackStatus", "lap_time_s", "pit_in", "pit_out"}


def estimate_stop_losses(raw: pd.DataFrame, cfg: Config, window: int = 5) -> pd.DataFrame:
    """Return one row per usable green-flag pit stop with its measured time loss (seconds)."""
    missing = _REQUIRED_COLS - set(raw.columns)
    if missing:
        raise ValueError(f"raw laps are missing columns needed for pit loss: {sorted(missing)}")

    rows: list[tuple[str, str, str, int, float]] = []
    for (race_id, circuit, driver), g in raw.groupby(["race_id", "circuit", "Driver"], sort=False):
        g = g.drop_duplicates("LapNumber", keep="last").set_index("LapNumber").sort_index()
        if g.empty:
            continue

        green = g["TrackStatus"].astype(str).eq("1")
        pit_in = parse_bool_series(g["pit_in"], False)
        pit_out = parse_bool_series(g["pit_out"], False)
        normal = g.loc[~pit_in & ~pit_out & green & (g.index > 1), "lap_time_s"].dropna()

        for lap in g.index[pit_in]:
            nxt = lap + 1
            if nxt not in g.index or not bool(pit_out.loc[nxt]):
                continue
            if not (bool(green.get(lap, False)) and bool(green.get(nxt, False))):
                continue
            t_in = float(g.at[lap, "lap_time_s"])
            t_out = float(g.at[nxt, "lap_time_s"])
            near = normal[(normal.index >= lap - window) & (normal.index <= nxt + window)]
            if len(near) < 4 or not (np.isfinite(t_in) and np.isfinite(t_out)):
                continue
            rows.append((str(race_id), str(circuit), str(driver), int(lap), t_in + t_out - 2.0 * float(near.median())))

    stops = pd.DataFrame(rows, columns=STOP_COLUMNS)
    lo, hi = cfg.pit_loss_bounds
    return stops[stops["pit_loss_s"].between(lo, hi)].reset_index(drop=True)


def circuit_pit_loss(stops: pd.DataFrame) -> pd.DataFrame:
    """Median pit-lane loss per circuit (pooled over seasons) and supporting stop count."""
    if stops.empty:
        return pd.DataFrame(columns=["circuit", "pit_loss_s", "n_stops"])
    return (
        stops.groupby("circuit")["pit_loss_s"]
        .agg(pit_loss_s="median", n_stops="size")
        .reset_index()
    )


def lookup_pit_loss(table: pd.DataFrame | None, circuit: str, cfg: Config) -> float:
    """Measured loss for ``circuit``, else measured global median, else config default."""
    if table is None or table.empty:
        return cfg.default_pit_loss_s
    row = table[table["circuit"] == circuit]
    if len(row) and int(row["n_stops"].iloc[0]) >= cfg.min_stops_for_estimate:
        return float(row["pit_loss_s"].iloc[0])
    measured = pd.to_numeric(table["pit_loss_s"], errors="coerce").dropna()
    if len(measured):
        return float(measured.median())
    return cfg.default_pit_loss_s
