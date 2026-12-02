"""Pit-wall decision layer: 5-lap pace forecast -> recommended pit lap.

The question answered is "if we box at the end of lap k, how much race time do we have
left to run, compared with every other k?". Two pace curves are compared, both fuel-corrected
(fuel burn is identical in every scenario, so it cancels):

  worn   stay-out pace: the model's 5-lap forecast, then a straight-line continuation of
         its fitted slope (never negative)
  fresh  pace on a new set: a starting pace plus a per-lap wear rate

Boxing at the end of lap k costs  sum(worn[:k]) + pit_loss + sum(fresh[:n-k])  over the n
laps left.  The pit loss already covers the slow in- and out-lap, so those two laps are
counted as ordinary laps on the tyres they are driven on.

Assumptions (deliberately simple): linear wear, no traffic after the stop, no tyre-life
limit, one stop considered. The decision is advisory - strategy would also weigh track
position, gaps and safety-car risk.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .clean import STINT_KEYS
from .config import Config


@dataclass(frozen=True)
class PitScenario:
    lap: int                      # last completed lap
    total_laps: int
    forecast: np.ndarray          # fuel-corrected pace of laps lap+1.. if we stay out (model output)
    fresh_pace: float             # fuel-corrected pace on a new set, first racing lap
    fresh_deg: float              # wear rate on the new set, s/lap
    pit_loss: float               # s
    must_stop: bool = True        # a compulsory stop is still outstanding
    actual: np.ndarray | None = None   # true pace of the forecast laps, when known (for the plot)

    @property
    def laps_left(self) -> int:
        return self.total_laps - self.lap


@dataclass
class PitRecommendation:
    action: str                   # "BOX" | "STAY_OUT"
    pit_lap: int | None           # lap on which to box (in-lap); for STAY_OUT, the projected one
    inside_forecast: bool         # is pit_lap within the model's forecast horizon?
    window: tuple[int, int] | None
    payback_laps: int | None      # laps until a stop has paid back the pit loss
    gain_vs_no_stop: float        # s saved by the best stop vs never stopping (can be < 0)
    worn: np.ndarray = field(repr=False)
    fresh: np.ndarray = field(repr=False)
    cost: np.ndarray = field(repr=False)     # race-time delta vs optimum for k = 1..n-1

    def summary(self, s: PitScenario) -> str:
        if self.pit_lap is None:
            return f"STAY OUT - no stop beats running to the flag (a stop would cost {-self.gain_vs_no_stop:.1f}s)"
        payback = f"pays back in {self.payback_laps} laps" if self.payback_laps else "does not pay back before the flag"
        window = f"window laps {self.window[0]}-{self.window[1]}" if self.window else ""
        if self.action == "BOX":
            return f"BOX on lap {self.pit_lap} (+{self.pit_lap - s.lap}); {window}; {payback}; gain {self.gain_vs_no_stop:.1f}s"
        return (f"STAY OUT - best stop is lap {self.pit_lap}, beyond the {len(s.forecast)}-lap forecast "
                f"(extrapolated); {window}; re-check next lap")


# --------------------------------------------------------------------------- #
# Simulator
# --------------------------------------------------------------------------- #
def worn_curve(forecast: np.ndarray, n: int) -> np.ndarray:
    """Stay-out pace for the next `n` laps: the forecast, then its fitted slope continued."""
    f = np.asarray(forecast, dtype=float)[:n]
    if n <= len(f):
        return f
    slope = max(np.polyfit(np.arange(len(f)), f, 1)[0], 0.0) if len(f) > 1 else 0.0
    return np.concatenate([f, f[-1] + slope * np.arange(1, n - len(f) + 1)])


def fresh_curve(pace: float, deg: float, n: int) -> np.ndarray:
    return pace + deg * np.arange(n)


def race_time_by_pit_lap(worn: np.ndarray, fresh: np.ndarray, pit_loss: float) -> np.ndarray:
    """Total time over the `n` remaining laps if boxing at the end of lap k, for k = 1..n-1."""
    n = len(worn)
    k = np.arange(1, n)
    return np.cumsum(worn)[k - 1] + pit_loss + np.cumsum(fresh)[n - k - 1]


def recommend(s: PitScenario, tolerance: float = 1.0) -> PitRecommendation:
    n = s.laps_left
    if n < 2:   # nothing left to optimise
        empty = np.array([])
        return PitRecommendation("STAY_OUT", None, False, None, None, 0.0, empty, empty, empty)

    worn, fresh = worn_curve(s.forecast, n), fresh_curve(s.fresh_pace, s.fresh_deg, n)
    total = race_time_by_pit_lap(worn, fresh, s.pit_loss)
    best_k = int(np.argmin(total)) + 1
    gain = float(worn.sum() - total[best_k - 1])          # > 0: stopping beats staying out

    lost = np.cumsum(worn - fresh)                         # time lost so far on worn rubber vs a new set
    paid = np.flatnonzero(lost >= s.pit_loss)
    payback = int(paid[0]) + 1 if len(paid) else None

    cost = total - total.min()
    near = np.flatnonzero(cost <= tolerance) + 1
    window = (s.lap + int(near.min()), s.lap + int(near.max()))

    if not s.must_stop and gain <= 0:
        return PitRecommendation("STAY_OUT", None, False, None, payback, gain, worn, fresh, cost)

    pit_lap = s.lap + best_k
    inside = best_k <= len(s.forecast)
    return PitRecommendation("BOX" if inside else "STAY_OUT", pit_lap, inside, window, payback, gain,
                             worn, fresh, cost)


# --------------------------------------------------------------------------- #
# Building a scenario from model output
# --------------------------------------------------------------------------- #
def fresh_deg_prior(df: pd.DataFrame, first_n: int = 10, min_laps: int = 6) -> dict[str, float]:
    """Median wear rate (s/lap) over the first laps of each stint, per compound, from training data."""
    slopes: dict[str, list[float]] = {}
    for (_, _, _), g in df.groupby(STINT_KEYS):
        g = g.sort_values("LapNumber").head(first_n)
        if len(g) >= min_laps and g["TyreLife"].nunique() > 1:
            slopes.setdefault(g["Compound"].iloc[0], []).append(np.polyfit(g["TyreLife"], g["pace_fc"], 1)[0])
    overall = float(np.median(np.concatenate([v for v in slopes.values()]))) if slopes else 0.05
    out = {c: max(float(np.median(v)), 0.0) for c, v in slopes.items()}
    return {c: out.get(c, max(overall, 0.0)) for c in ("SOFT", "MEDIUM", "HARD")}


def scenario_from_row(df: pd.DataFrame, idx: int, model, features: list[str], cfg: Config,
                      pit_loss: float, deg_prior: dict[str, float]) -> PitScenario:
    """Turn one dataset row (a driver at the end of a lap) into a PitScenario via the forecast model."""
    row = df.loc[[idx]]
    pace_ref = float(row["pace_ref"].iloc[0])
    raw_pred = model.predict_at(df, idx, features) if hasattr(model, "predict_at") else model.predict(row[features])
    forecast = pace_ref + raw_pred[0]

    r = row.iloc[0]
    stint = df[(df["race_id"] == r["race_id"]) & (df["Driver"] == r["Driver"])
               & (df["Stint"] == r["Stint"]) & (df["LapNumber"] <= r["LapNumber"])].sort_values("LapNumber")
    fresh_pace = float(stint["pace_fc"].head(3).median())

    actual = pace_ref + row[cfg.target_cols].to_numpy(dtype=float)[0]
    return PitScenario(
        lap=int(r["LapNumber"]), total_laps=int(r["race_laps"]), forecast=forecast,
        fresh_pace=fresh_pace, fresh_deg=deg_prior[r["Compound"]], pit_loss=pit_loss,
        must_stop=int(r["Stint"]) == 1,                    # first stint: a compulsory stop is still due
        actual=actual if np.isfinite(actual).any() else None,
    )


# --------------------------------------------------------------------------- #
# Visual
# --------------------------------------------------------------------------- #
def plot_recommendation(s: PitScenario, rec: PitRecommendation, path: Path, title: str = "") -> None:
    n, h = s.laps_left, len(s.forecast)
    laps = s.lap + np.arange(1, n + 1)
    fig, ax = plt.subplots(3, 1, figsize=(8, 10), sharex=True)

    # 1. pace curves
    a = ax[0]
    a.axvspan(laps[0] - 0.5, laps[h - 1] + 0.5, color="tab:blue", alpha=0.08, label="model forecast window")
    a.plot(laps[:h], rec.worn[:h], "o-", color="tab:red", label="stay out (forecast)")
    a.plot(laps[h - 1:], rec.worn[h - 1:], "--", color="tab:red", label="stay out (extrapolated)")
    a.plot(laps, rec.fresh, color="tab:green", label="new tyres")
    if s.actual is not None:
        a.plot(laps[:h], s.actual, "k.", label="actual")
    a.set(ylabel="fuel-corrected pace (s)", title="Pace if we stay out vs. new tyres")
    a.legend(fontsize=8)

    # 2. cumulative time lost on worn tyres vs the pit-lane loss
    a = ax[1]
    a.plot(laps, np.cumsum(rec.worn - rec.fresh), color="tab:red")
    a.axhline(s.pit_loss, color="k", ls=":", label=f"pit-lane loss {s.pit_loss:.1f}s")
    if rec.payback_laps:
        a.axvline(s.lap + rec.payback_laps, color="tab:orange", ls="--", label=f"pays back after {rec.payback_laps} laps")
    a.set(ylabel="cumulative time lost (s)", title="Time lost on worn tyres vs. cost of stopping")
    a.legend(fontsize=8)

    # 3. race time by pit lap
    a = ax[2]
    a.plot(laps[:-1], rec.cost, color="tab:purple")
    if rec.window:
        a.axvspan(rec.window[0] - 0.5, rec.window[1] + 0.5, color="tab:green", alpha=0.18, label="pit window")
    if rec.pit_lap:
        a.plot(rec.pit_lap, rec.cost[rec.pit_lap - s.lap - 1], "r*", ms=16, label=f"optimum: lap {rec.pit_lap}")
    a.axvline(laps[h - 1] + 0.5, color="tab:blue", ls=":", label="end of forecast")
    a.set(xlabel="lap", ylabel="race time vs. best (s)", title="Total race time by pit lap (lower is better)")
    a.legend(fontsize=8)

    fig.suptitle(f"{title}\n{rec.summary(s)}", fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
