"""Pit-wall decision layer: 5-lap pace forecast -> recommended pit lap & window.

Compares total remaining race time for boxing at the end of every lap ``k``:

    T(k) = sum(worn[:k]) + pit_loss + sum(fresh[:n - k])

Both ``worn`` and ``fresh`` are fuel-corrected (fuel burn cancels identically across
every pit-lap option). ``pit_loss`` already absorbs the slow in-lap and out-lap.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import matplotlib

if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .clean import STINT_KEYS
from .config import Config


@dataclass(frozen=True)
class PitScenario:
    lap: int                            # last completed lap
    total_laps: int
    forecast: np.ndarray                # fuel-corrected pace for laps lap+1.. if staying out
    fresh_pace: float                   # fuel-corrected pace on a fresh set, first racing lap
    fresh_deg: float                    # expected wear rate on fresh set, s/lap
    pit_loss: float                     # track-specific pit-lane loss, s
    must_stop: bool = True              # True if a mandatory dry-compound stop is still owed
    actual: np.ndarray | None = None    # true future pace when known (for retrospective charts)

    @property
    def laps_left(self) -> int:
        return self.total_laps - self.lap


@dataclass
class PitRecommendation:
    action: str                         # "BOX" | "STAY_OUT"
    pit_lap: int | None                 # optimal lap to box (in-lap), or None if no stop helps
    inside_forecast: bool               # True if pit_lap lies within the 5-lap forecast horizon
    window: tuple[int, int] | None      # all laps within tolerance of the optimum
    payback_laps: int | None            # laps until cumulative worn-tyre loss exceeds pit_loss
    gain_vs_no_stop: float              # seconds saved by optimal stop vs never stopping
    worn: np.ndarray = field(repr=False)
    fresh: np.ndarray = field(repr=False)
    cost: np.ndarray = field(repr=False)  # delta race time vs optimum for k = 1..n-1

    def summary(self, s: PitScenario) -> str:
        if self.pit_lap is None and len(self.worn) == 0:
            return "STAY OUT - fewer than two laps remain; no pit decision"
        if self.pit_lap is None:
            return f"STAY OUT - no stop beats running to the flag (a stop would cost {-self.gain_vs_no_stop:.1f}s)"
        payback = f"pays back in {self.payback_laps} laps" if self.payback_laps else "does not pay back before the flag"
        window = f"window laps {self.window[0]}-{self.window[1]}" if self.window else ""
        if self.action == "BOX":
            return (
                f"BOX on lap {self.pit_lap} (+{self.pit_lap - s.lap}); "
                f"{window}; {payback}; gain {self.gain_vs_no_stop:.1f}s"
            )
        return (
            f"STAY OUT - best stop is lap {self.pit_lap}, beyond the {len(s.forecast)}-lap forecast "
            f"(extrapolated); {window}; re-check next lap"
        )


# --------------------------------------------------------------------------- #
# Simulator
# --------------------------------------------------------------------------- #
def worn_curve(forecast: np.ndarray, n: int) -> np.ndarray:
    """Stay-out pace for the next ``n`` laps: model forecast, then non-negative slope extrapolation."""
    f = np.asarray(forecast, dtype=float)[:n]
    if n <= len(f):
        return f
    slope = max(float(np.polyfit(np.arange(len(f)), f, 1)[0]), 0.0) if len(f) > 1 else 0.0
    return np.concatenate([f, f[-1] + slope * np.arange(1, n - len(f) + 1)])


def fresh_curve(pace: float, deg: float, n: int) -> np.ndarray:
    """Linear wear curve starting from fresh-tyre pace."""
    return pace + deg * np.arange(n, dtype=float)


def race_time_by_pit_lap(worn: np.ndarray, fresh: np.ndarray, pit_loss: float) -> np.ndarray:
    """Total time over ``n`` remaining laps if boxing at the end of lap ``k`` (``k = 1..n-1``)."""
    n = len(worn)
    k = np.arange(1, n)
    return np.cumsum(worn)[k - 1] + pit_loss + np.cumsum(fresh)[n - k - 1]


def recommend(s: PitScenario, tolerance: float = 1.0) -> PitRecommendation:
    """Evaluate every remaining pit lap and output an actionable strategy recommendation."""
    n = s.laps_left
    if n < 2:
        empty = np.array([], dtype=float)
        return PitRecommendation("STAY_OUT", None, False, None, None, 0.0, empty, empty, empty)

    worn = worn_curve(s.forecast, n)
    fresh = fresh_curve(s.fresh_pace, s.fresh_deg, n)
    total = race_time_by_pit_lap(worn, fresh, s.pit_loss)
    best_k = int(np.argmin(total)) + 1
    gain = float(worn.sum() - total[best_k - 1])

    lost = np.cumsum(worn - fresh)
    paid = np.flatnonzero(lost >= s.pit_loss)
    payback = int(paid[0]) + 1 if len(paid) else None

    cost = total - total.min()
    near = np.flatnonzero(cost <= tolerance) + 1
    window = (s.lap + int(near.min()), s.lap + int(near.max()))

    if not s.must_stop and gain <= 0.0:
        return PitRecommendation("STAY_OUT", None, False, None, payback, gain, worn, fresh, cost)

    pit_lap = s.lap + best_k
    inside = best_k <= len(s.forecast)
    return PitRecommendation(
        "BOX" if inside else "STAY_OUT",
        pit_lap,
        inside,
        window,
        payback,
        gain,
        worn,
        fresh,
        cost,
    )


# --------------------------------------------------------------------------- #
# Building scenarios from model outputs
# --------------------------------------------------------------------------- #
def fresh_deg_prior(df: pd.DataFrame, first_n: int = 10, min_laps: int = 6) -> dict[str, float]:
    """Median wear rate (s/lap) over the opening laps of training stints, per dry compound."""
    slopes: dict[str, list[float]] = {}
    for _, g in df.groupby(STINT_KEYS, sort=False):
        g = g.sort_values("LapNumber").head(first_n).dropna(subset=["TyreLife", "pace_fc"])
        if len(g) >= min_laps and g["TyreLife"].nunique() > 1:
            slope = float(np.polyfit(g["TyreLife"], g["pace_fc"], 1)[0])
            if np.isfinite(slope):
                slopes.setdefault(str(g["Compound"].iloc[0]), []).append(slope)
    overall = float(np.median(np.concatenate(list(slopes.values())))) if slopes else 0.05
    out = {c: max(float(np.median(v)), 0.0) for c, v in slopes.items()}
    return {c: out.get(c, max(overall, 0.0)) for c in ("SOFT", "MEDIUM", "HARD")}


def scenario_from_row(
    df: pd.DataFrame,
    idx: int,
    model,
    features: list[str],
    cfg: Config,
    pit_loss: float,
    deg_prior: dict[str, float],
    forecast_delta: np.ndarray | None = None,
) -> PitScenario:
    """Turn one dataset row into a ``PitScenario`` using either ``model`` or a precomputed delta."""
    row = df.loc[[idx]]
    pace_ref = float(row["pace_ref"].iloc[0])
    if forecast_delta is None:
        if getattr(model, "requires_full_frame", False):
            # Sequence models need preceding laps in the same stint.
            r0 = row.iloc[0]
            stint_slice = df[
                (df["race_id"] == r0["race_id"])
                & (df["Driver"] == r0["Driver"])
                & (df["Stint"] == r0["Stint"])
                & (df["LapNumber"] <= r0["LapNumber"])
            ].sort_values("LapNumber")
            forecast_delta = np.asarray(model.predict(stint_slice)[-1], dtype=float)
        else:
            forecast_delta = np.asarray(model.predict(row[features])[0], dtype=float)
    forecast = pace_ref + np.asarray(forecast_delta, dtype=float)

    r = row.iloc[0]
    stint = df[
        (df["race_id"] == r["race_id"])
        & (df["Driver"] == r["Driver"])
        & (df["Stint"] == r["Stint"])
        & (df["LapNumber"] <= r["LapNumber"])
    ].sort_values("LapNumber")
    fresh_pace = float(stint["pace_fc"].head(3).median()) if len(stint) else pace_ref

    actual = None
    if set(cfg.target_cols).issubset(row.columns):
        cand = pace_ref + row[cfg.target_cols].to_numpy(dtype=float)[0]
        if np.isfinite(cand).any():
            actual = cand

    return PitScenario(
        lap=int(r["LapNumber"]),
        total_laps=int(r["race_laps"]),
        forecast=forecast,
        fresh_pace=fresh_pace,
        fresh_deg=deg_prior.get(str(r["Compound"]), 0.05),
        pit_loss=pit_loss,
        must_stop=int(r["Stint"]) == 1,
        actual=actual,
    )


def compare_pit_recommendations(
    df: pd.DataFrame,
    idx: int,
    forecasts_by_model: dict[str, np.ndarray],
    cfg: Config,
    pit_loss: float,
    deg_prior: dict[str, float],
) -> pd.DataFrame:
    """Compare pit-wall decisions across multiple forecasting models at the exact same lap."""
    rows = []
    for name, delta in forecasts_by_model.items():
        s = scenario_from_row(df, idx, None, [], cfg, pit_loss, deg_prior, forecast_delta=delta)
        rec = recommend(s, cfg.window_tolerance_s)
        rows.append({
            "model": name,
            "action": rec.action,
            "pit_lap": rec.pit_lap,
            "window": f"{rec.window[0]}-{rec.window[1]}" if rec.window else "-",
            "payback_laps": rec.payback_laps,
            "gain_vs_no_stop_s": round(rec.gain_vs_no_stop, 2),
            "forecast_5lap_sum_s": round(float(s.forecast.sum()), 2),
        })
    return pd.DataFrame(rows)


def simulate_stint_decisions(
    df: pd.DataFrame,
    race_id: str,
    driver: str,
    stint_no: int,
    predict_delta_fn: Callable[[pd.DataFrame], np.ndarray],
    cfg: Config,
    pit_loss: float,
    deg_prior: dict[str, float],
) -> pd.DataFrame:
    """Replay a driver's stint lap-by-lap (live pit-wall simulation) and log recommendations."""
    stint_df = df[
        (df["race_id"] == race_id) & (df["Driver"] == driver) & (df["Stint"] == stint_no)
    ].sort_values("LapNumber").reset_index(drop=True)
    if stint_df.empty:
        return pd.DataFrame()

    all_deltas = np.asarray(predict_delta_fn(stint_df), dtype=float)
    records = []
    for i in range(len(stint_df)):
        s = scenario_from_row(stint_df, i, None, [], cfg, pit_loss, deg_prior, forecast_delta=all_deltas[i])
        rec = recommend(s, cfg.window_tolerance_s)
        row = stint_df.iloc[i]
        records.append({
            "lap": int(row["LapNumber"]),
            "tyre_life": int(row["TyreLife"]),
            "compound": str(row["Compound"]),
            "pace_fc_s": round(float(row["pace_fc"]), 3),
            "pred_lap_plus1_s": round(float(s.forecast[0]), 3),
            "pred_lap_plus5_s": round(float(s.forecast[-1]), 3),
            "action": rec.action,
            "opt_pit_lap": rec.pit_lap,
            "window_lo": rec.window[0] if rec.window else np.nan,
            "window_hi": rec.window[1] if rec.window else np.nan,
            "gain_s": round(float(rec.gain_vs_no_stop), 2),
        })
    return pd.DataFrame(records)


# --------------------------------------------------------------------------- #
# Visuals
# --------------------------------------------------------------------------- #
def plot_recommendation(s: PitScenario, rec: PitRecommendation, path: Path, title: str = "") -> None:
    """Three-panel pit-wall dashboard: pace curves, cumulative wear vs pit loss, race time vs pit lap."""
    n, h = s.laps_left, len(s.forecast)
    fig, ax = plt.subplots(3, 1, figsize=(8.5, 10), sharex=True)
    if n < 2 or h == 0:
        for a in ax:
            a.axis("off")
        ax[0].text(
            0.5, 0.5, "Fewer than two laps remain; no pit decision to plot.",
            ha="center", va="center", transform=ax[0].transAxes,
        )
        fig.suptitle(title, fontsize=10)
        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=130)
        plt.close(fig)
        return

    laps = s.lap + np.arange(1, n + 1)
    h_eff = min(h, n)

    # Panel 1: pace curves
    a = ax[0]
    a.axvspan(laps[0] - 0.5, laps[h_eff - 1] + 0.5, color="tab:blue", alpha=0.08, label="model forecast window")
    a.plot(laps[:h_eff], rec.worn[:h_eff], "o-", color="tab:red", label="stay out (forecast)")
    a.plot(laps[h_eff - 1:], rec.worn[h_eff - 1:], "--", color="tab:red", label="stay out (extrapolated)")
    a.plot(laps, rec.fresh, color="tab:green", label="new tyres")
    if s.actual is not None:
        actual = np.asarray(s.actual, dtype=float)[:h_eff]
        a.plot(laps[:len(actual)], actual, "k.", ms=8, label="actual")
    a.set(ylabel="fuel-corrected pace (s)", title="Pace if we stay out vs. new tyres")
    a.grid(alpha=0.25)
    a.legend(fontsize=8)

    # Panel 2: cumulative time lost on worn tyres vs pit-lane loss
    a = ax[1]
    a.plot(laps, np.cumsum(rec.worn - rec.fresh), color="tab:red", lw=2.0)
    a.axhline(s.pit_loss, color="k", ls=":", label=f"pit-lane loss {s.pit_loss:.1f}s")
    if rec.payback_laps:
        a.axvline(
            s.lap + rec.payback_laps,
            color="tab:orange",
            ls="--",
            label=f"pays back after {rec.payback_laps} laps",
        )
    a.set(ylabel="cumulative time lost (s)", title="Time lost on worn tyres vs. cost of stopping")
    a.grid(alpha=0.25)
    a.legend(fontsize=8)

    # Panel 3: race time delta by pit lap
    a = ax[2]
    a.plot(laps[:-1], rec.cost, color="tab:purple", lw=2.0)
    if rec.window:
        a.axvspan(rec.window[0] - 0.5, rec.window[1] + 0.5, color="tab:green", alpha=0.18, label="pit window")
    if rec.pit_lap is not None:
        a.plot(rec.pit_lap, rec.cost[rec.pit_lap - s.lap - 1], "r*", ms=16, label=f"optimum: lap {rec.pit_lap}")
    a.axvline(laps[h_eff - 1] + 0.5, color="tab:blue", ls=":", label="end of forecast")
    a.set(xlabel="lap", ylabel="race time vs. best (s)", title="Total race time by pit lap (lower is better)")
    a.grid(alpha=0.25)
    a.legend(fontsize=8)

    fig.suptitle(f"{title}\n{rec.summary(s)}", fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_stint_replay(replay: pd.DataFrame, path: Path, title: str = "Live Pit-Wall Replay") -> None:
    """Visualize how fuel-corrected pace and optimal pit window evolve lap-by-lap across a stint."""
    if replay.empty:
        return
    fig, ax = plt.subplots(2, 1, figsize=(9.5, 7), sharex=True)

    ax[0].plot(replay["lap"], replay["pace_fc_s"], "ko-", lw=1.6, label="observed fuel-corrected pace")
    ax[0].plot(replay["lap"], replay["pred_lap_plus5_s"], "r^--", lw=1.5, label="predicted pace (+5 laps)")
    ax[0].set(ylabel="fuel-corrected pace (s)", title=f"{title}: stint degradation & +5-lap forecast")
    ax[0].grid(alpha=0.25)
    ax[0].legend(fontsize=8)

    ax[1].fill_between(
        replay["lap"], replay["window_lo"], replay["window_hi"],
        color="tab:green", alpha=0.2, label="recommended pit window",
    )
    ax[1].plot(replay["lap"], replay["opt_pit_lap"], "b-o", lw=1.6, label="optimal pit lap")
    ax[1].plot(replay["lap"], replay["lap"], "k:", lw=1.2, label="current lap (y = x)")
    box_rows = replay[replay["action"] == "BOX"]
    if not box_rows.empty:
        ax[1].scatter(box_rows["lap"], box_rows["opt_pit_lap"], color="tab:red", s=70, zorder=5, label="BOX call")
    ax[1].set(xlabel="current race lap", ylabel="recommended pit lap", title="Pit-window evolution lap by lap")
    ax[1].grid(alpha=0.25)
    ax[1].legend(fontsize=8)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
