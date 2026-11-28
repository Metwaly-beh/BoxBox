"""Synthetic races in exactly the schema `ingest.load_race` produces.

Used for the offline demo and the test-suite. The generating process has known ground
truth (fuel burn, compound-specific wear, pit loss, safety cars, traffic, deleted laps),
so each pipeline stage can be checked against what it is supposed to recover.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FUEL_EFFECT = 0.03   # s/kg, must match Config.fuel_effect_s_per_kg for exact recovery
START_FUEL = 110.0

# compound -> (pace offset vs MEDIUM [s], linear wear [s/lap], quadratic wear [s/lap^2])
COMPOUNDS = {
    "SOFT":   (-0.60, 0.075, 0.0020),
    "MEDIUM": (0.00, 0.040, 0.0009),
    "HARD":   (0.50, 0.025, 0.0004),
}
DRIVERS = ["VER", "PER", "HAM", "RUS", "LEC", "SAI", "NOR", "PIA", "ALO", "STR",
           "GAS", "OCO", "ALB", "SAR", "TSU", "RIC", "BOT", "ZHO", "MAG", "HUL"]


def _plan_stints(rng: np.random.Generator, race_laps: int) -> list[tuple[str, int]]:
    n_stints = int(rng.choice([2, 3], p=[0.6, 0.4]))
    while True:
        lengths = np.round(race_laps * rng.dirichlet(np.full(n_stints, 12.0))).astype(int)
        lengths[-1] = race_laps - lengths[:-1].sum()
        compounds = list(rng.choice(list(COMPOUNDS), size=n_stints))
        if lengths.min() >= 8 and len(set(compounds)) >= 2:
            return list(zip(compounds, lengths.tolist()))


def make_race(rng: np.random.Generator, year: int, rnd: int, with_telemetry: bool = True) -> pd.DataFrame:
    race_laps = int(rng.integers(50, 71))
    base = rng.uniform(78, 102)
    pit_loss = rng.uniform(19.5, 25.0)
    abrasion = rng.uniform(0.8, 1.3)
    laps = np.arange(1, race_laps + 1)
    track_temp = rng.uniform(26, 46) + np.cumsum(rng.normal(0, 0.25, race_laps))
    fuel = START_FUEL * (race_laps - laps + 1) / race_laps
    team_offset = rng.normal(0, 0.4, 10)
    ft_base, brake_base = rng.uniform(0.50, 0.75), rng.uniform(0.08, 0.16)
    speed_base = rng.uniform(280, 330)

    sc_laps: set[int] = set()
    if rng.random() < 0.5:                                  # one safety-car period in half the races
        start = int(rng.integers(8, race_laps - 8))
        sc_laps = set(range(start, start + int(rng.integers(3, 5))))
    yellow_laps = set(rng.choice(laps, size=2, replace=False).tolist()) - sc_laps

    rows = []
    for d, code in enumerate(DRIVERS):
        offset = team_offset[d // 2] + rng.normal(0, 0.12)
        lap = 0
        stints = _plan_stints(rng, race_laps)
        for stint_no, (compound, n) in enumerate(stints, start=1):
            c_off, lin, quad = COMPOUNDS[compound]
            for tyre_life in range(1, n + 1):
                lap += 1
                i = lap - 1
                wear = abrasion * (lin * tyre_life + quad * tyre_life**2) * (1 + 0.015 * (track_temp[i] - 35))
                t = base + offset + FUEL_EFFECT * fuel[i] + c_off + wear + rng.normal(0, 0.20)
                pit_in = tyre_life == n and stint_no < len(stints)
                pit_out = tyre_life == 1 and stint_no > 1
                status = "1"
                if lap in sc_laps:
                    t, status = t * 1.35, "4"
                elif lap in yellow_laps:
                    t, status = t + 1.0, "2"
                if lap == 1:
                    t += 6.0
                if pit_in:
                    t += 0.4 * (pit_loss + rng.normal(0, 0.6))
                if pit_out:
                    t += 0.6 * (pit_loss + rng.normal(0, 0.6))
                if rng.random() < 0.02:                     # traffic / mistake
                    t += rng.uniform(1.0, 4.0)

                row = dict(
                    Driver=code, Team=f"Team{d // 2}", LapNumber=lap, Stint=stint_no, Compound=compound,
                    TyreLife=float(tyre_life), FreshTyre=1.0, TrackStatus=status,
                    IsAccurate=not (pit_in or pit_out or lap == 1),
                    Deleted=bool(rng.random() < 0.003), lap_time_s=t, pit_in=pit_in, pit_out=pit_out,
                    SpeedI1=speed_base - 40 + rng.normal(0, 3), SpeedI2=speed_base - 20 + rng.normal(0, 3),
                    SpeedFL=speed_base - 10 + rng.normal(0, 3), SpeedST=speed_base + rng.normal(0, 3),
                )
                if with_telemetry:                          # drivers lift & coast a little more as tyres wear
                    row["full_throttle_frac"] = ft_base - 0.012 * wear + rng.normal(0, 0.01)
                    row["brake_frac"] = brake_base + rng.normal(0, 0.005)
                    row["coast_frac"] = 0.02 + 0.006 * wear + rng.normal(0, 0.004)
                rows.append(row)

    df = pd.DataFrame(rows).sort_values(["Driver", "LapNumber"]).reset_index(drop=True)
    df["t_end_s"] = 90.0 + df.groupby("Driver")["lap_time_s"].cumsum()
    df["Position"] = df.groupby("LapNumber")["t_end_s"].rank(method="first")

    lap_idx = df["LapNumber"].to_numpy() - 1
    df["TrackTemp"] = track_temp[lap_idx]
    df["AirTemp"] = 0.55 * track_temp[lap_idx] + 6
    df["Humidity"] = 45 - 0.4 * (track_temp[lap_idx] - 30) + rng.normal(0, 1, len(df))
    df["Pressure"] = 1010.0
    df["Rainfall"] = 0.0
    df["WindDirection"] = rng.uniform(0, 360, len(df))
    df["WindSpeed"] = np.abs(rng.normal(2.5, 1.0, len(df)))

    return df.assign(race_id=f"{year}_{rnd:02d}", circuit=f"Synthetic GP {rnd}", year=year, round=rnd,
                     race_laps=race_laps, true_pit_loss=pit_loss)


def make_season(n_races: int = 14, seed: int = 0, with_telemetry: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    races = [make_race(rng, 2023 + i // 10, i % 10 + 1, with_telemetry) for i in range(n_races)]
    return pd.concat(races, ignore_index=True)
