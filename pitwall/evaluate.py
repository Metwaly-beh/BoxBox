"""Metrics and error analysis for the multi-lap pace forecast."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

AGE_BINS = [0, 5, 10, 15, 20, 25, 100]


def horizon_metrics(Y: np.ndarray, P: np.ndarray, model: str) -> pd.DataFrame:
    """MAE / RMSE per forecast lap (seconds)."""
    rows = []
    for h in range(Y.shape[1]):
        ok = np.isfinite(Y[:, h])
        err = P[ok, h] - Y[ok, h]
        rows.append({"model": model, "horizon": h + 1, "mae": np.abs(err).mean(),
                     "rmse": np.sqrt((err**2).mean()), "n": int(ok.sum())})
    return pd.DataFrame(rows)


def cumulative_mae(Y: np.ndarray, P: np.ndarray) -> float:
    """MAE of the *summed* 5-lap loss, the quantity the pit-wall layer actually uses (full-horizon rows only)."""
    full = np.isfinite(Y).all(axis=1)
    return float(np.abs(P[full].sum(axis=1) - Y[full].sum(axis=1)).mean())


def breakdown(df: pd.DataFrame, Y: np.ndarray, P: np.ndarray, by: pd.Series) -> pd.DataFrame:
    """Mean absolute error (over horizons) grouped by an arbitrary label, e.g. compound or race."""
    err = np.abs(P - Y)
    has_target = np.isfinite(err).any(axis=1)
    per_row = np.full(len(df), np.nan)
    per_row[has_target] = np.nanmean(err[has_target], axis=1)
    return (pd.DataFrame({"group": by.to_numpy(), "mae": per_row}).dropna()
            .groupby("group", observed=True)["mae"].agg(["mean", "size"])
            .rename(columns={"mean": "mae", "size": "n"}).reset_index())


def error_analysis(test: pd.DataFrame, Y: np.ndarray, preds: dict[str, np.ndarray]) -> dict[str, pd.DataFrame]:
    age = pd.cut(test["TyreLife"], AGE_BINS, right=True).astype(str)
    out = {
        "horizon": pd.concat([horizon_metrics(Y, P, name) for name, P in preds.items()], ignore_index=True),
        "compound": [], "tyre_age": [], "race": [],
    }
    for key, labels in (("compound", test["Compound"]), ("tyre_age", age), ("race", test["race_id"])):
        out[key] = pd.concat([breakdown(test, Y, P, labels).assign(model=name) for name, P in preds.items()],
                             ignore_index=True)
    return out


def plot_error_analysis(analysis: dict[str, pd.DataFrame], Y: np.ndarray, best_pred: np.ndarray,
                        best_name: str, importance: pd.Series | None, path: Path) -> None:
    fig, ax = plt.subplots(2, 2, figsize=(12, 9))

    for name, g in analysis["horizon"].groupby("model", sort=False):
        ax[0, 0].plot(g["horizon"], g["mae"], marker="o", label=name)
    ax[0, 0].set(title="Error grows with forecast distance", xlabel="laps ahead", ylabel="MAE (s)",
                 xticks=range(1, int(analysis["horizon"]["horizon"].max()) + 1))
    ax[0, 0].legend(fontsize=8)

    order = [str(c) for c in pd.cut(pd.Series([3, 8, 13, 18, 23, 40]), AGE_BINS)]
    for name, g in analysis["tyre_age"].groupby("model", sort=False):
        g = g.set_index("group").reindex(order)
        ax[0, 1].plot(range(len(order)), g["mae"].to_numpy(), marker="o", label=name)
    ax[0, 1].set(title="Error by tyre age", xlabel="tyre life (laps)", ylabel="MAE (s)",
                 xticks=range(len(order)))
    ax[0, 1].set_xticklabels([o.replace("(", "").replace("]", "").replace(", ", "-") for o in order])

    h = Y.shape[1] - 1
    ok = np.isfinite(Y[:, h])
    ax[1, 0].scatter(Y[ok, h], best_pred[ok, h], s=4, alpha=0.25)
    lim = np.nanpercentile(np.abs(Y[ok, h]), 99.5)
    ax[1, 0].plot([-lim, lim], [-lim, lim], "k--", lw=1)
    ax[1, 0].set(title=f"{best_name}: predicted vs actual, lap +{h + 1}", xlabel="actual delta (s)",
                 ylabel="predicted delta (s)", xlim=(-lim, lim), ylim=(-lim, lim))

    if importance is not None:
        top = importance.head(10)[::-1]
        ax[1, 1].barh(top.index, top.to_numpy())
        ax[1, 1].set(title="What the model relies on", xlabel="importance")
    else:
        ax[1, 1].axis("off")

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
