"""Track-specific pit-lane time loss, measured from the data instead of hard-coded.

Loss of one stop = (in-lap + out-lap) - 2 x the driver's normal green-flag lap time nearby.
Stops under yellow / SC / VSC are ignored because the field is slow and the stop is "cheap".
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config


def estimate_stop_losses(raw: pd.DataFrame, cfg: Config, window: int = 5) -> pd.DataFrame:
    """One row per usable green-flag stop: race_id, circuit, Driver, LapNumber, pit_loss_s."""
    rows = []
    for (race_id, circuit, driver), g in raw.groupby(["race_id", "circuit", "Driver"]):
        g = g.drop_duplicates("LapNumber").set_index("LapNumber").sort_index()
        green = g["TrackStatus"].eq("1")
        normal = g.loc[~g["pit_in"] & ~g["pit_out"] & green & (g.index > 1), "lap_time_s"].dropna()

        for lap in g.index[g["pit_in"]]:
            nxt = lap + 1
            if nxt not in g.index or not g.at[nxt, "pit_out"] or not (green[lap] and green[nxt]):
                continue
            t_in, t_out = g.at[lap, "lap_time_s"], g.at[nxt, "lap_time_s"]
            near = normal[(normal.index >= lap - window) & (normal.index <= nxt + window)]
            if len(near) < 4 or np.isnan(t_in) or np.isnan(t_out):
                continue
            rows.append((race_id, circuit, driver, lap, t_in + t_out - 2 * near.median()))

    stops = pd.DataFrame(rows, columns=["race_id", "circuit", "Driver", "LapNumber", "pit_loss_s"])
    lo, hi = cfg.pit_loss_bounds
    return stops[stops["pit_loss_s"].between(lo, hi)].reset_index(drop=True)


def circuit_pit_loss(stops: pd.DataFrame) -> pd.DataFrame:
    """Median loss per circuit (pooled over seasons) and how many stops back it."""
    return (stops.groupby("circuit")["pit_loss_s"]
            .agg(pit_loss_s="median", n_stops="size")
            .reset_index())


def lookup_pit_loss(table: pd.DataFrame, circuit: str, cfg: Config) -> float:
    """Measured loss for `circuit`, or the config default when there is too little data."""
    row = table[table["circuit"] == circuit]
    if len(row) and int(row["n_stops"].iloc[0]) >= cfg.min_stops_for_estimate:
        return float(row["pit_loss_s"].iloc[0])
    return cfg.default_pit_loss_s
