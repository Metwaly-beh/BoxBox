"""Metrics, bootstrapped confidence intervals, degradation analysis, and figures."""
from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

AGE_BINS = [0, 5, 10, 15, 20, 25, 100]


def horizon_metrics(Y: np.ndarray, P: np.ndarray, model: str) -> pd.DataFrame:
    """MAE and RMSE per forecast lap ahead (seconds)."""
    rows = []
    for h in range(Y.shape[1]):
        ok = np.isfinite(Y[:, h]) & np.isfinite(P[:, h])
        if ok.any():
            err = P[ok, h] - Y[ok, h]
            mae = float(np.abs(err).mean())
            rmse = float(np.sqrt((err ** 2).mean()))
        else:
            mae = rmse = float("nan")
        rows.append({"model": model, "horizon": h + 1, "mae": mae, "rmse": rmse, "n": int(ok.sum())})
    return pd.DataFrame(rows)


def cumulative_mae(Y: np.ndarray, P: np.ndarray) -> float:
    """MAE of the *summed* 5-lap time loss (the quantity the pit-wall layer consumes)."""
    full = np.isfinite(Y).all(axis=1) & np.isfinite(P).all(axis=1)
    if not full.any():
        return float("nan")
    return float(np.abs(P[full].sum(axis=1) - Y[full].sum(axis=1)).mean())


def bootstrap_cumulative_mae_ci(
    Y: np.ndarray,
    P: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Bootstrap 95 % confidence interval ``(point, ci_lo, ci_hi)`` for cumulative 5-lap MAE."""
    full = np.isfinite(Y).all(axis=1) & np.isfinite(P).all(axis=1)
    if not full.any():
        return (float("nan"), float("nan"), float("nan"))
    errs = np.abs(P[full].sum(axis=1) - Y[full].sum(axis=1))
    point = float(errs.mean())
    if len(errs) < 2:
        return (point, point, point)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(errs), size=(n_boot, len(errs)))
    boot_means = errs[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return (point, float(lo), float(hi))


def degradation_slope_mae(Y: np.ndarray, P: np.ndarray) -> float:
    """MAE (s/lap) between predicted and actual linear wear slope across the 5-lap horizon.

    Measures whether a model captures the *shape/rate* of multi-lap tyre degradation,
    not just its average offset.
    """
    full = np.isfinite(Y).all(axis=1) & np.isfinite(P).all(axis=1)
    if not full.any() or Y.shape[1] < 2:
        return float("nan")
    h = np.arange(Y.shape[1], dtype=float)
    h_centered = h - h.mean()
    denom = float((h_centered ** 2).sum())
    true_slope = ((Y[full] - Y[full].mean(axis=1, keepdims=True)) * h_centered).sum(axis=1) / denom
    pred_slope = ((P[full] - P[full].mean(axis=1, keepdims=True)) * h_centered).sum(axis=1) / denom
    return float(np.abs(pred_slope - true_slope).mean())


def breakdown(df: pd.DataFrame, Y: np.ndarray, P: np.ndarray, by: pd.Series) -> pd.DataFrame:
    """Mean absolute error (over horizons) grouped by a slice label (compound, tyre age, race)."""
    err = np.abs(P - Y)
    has_target = np.isfinite(err).any(axis=1)
    per_row = np.full(len(df), np.nan)
    if has_target.any():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            per_row[has_target] = np.nanmean(err[has_target], axis=1)
    return (
        pd.DataFrame({"group": by.to_numpy(), "mae": per_row})
        .dropna()
        .groupby("group", observed=True)["mae"]
        .agg(["mean", "size"])
        .rename(columns={"mean": "mae", "size": "n"})
        .reset_index()
    )


def error_analysis(test: pd.DataFrame, Y: np.ndarray, preds: dict[str, np.ndarray]) -> dict[str, pd.DataFrame]:
    """Build horizon, compound, tyre-age, and race error breakdown tables for every model."""
    age = pd.cut(test["TyreLife"], AGE_BINS, right=True).astype(str)
    out: dict[str, pd.DataFrame] = {
        "horizon": pd.concat([horizon_metrics(Y, P, name) for name, P in preds.items()], ignore_index=True),
    }
    for key, labels in (("compound", test["Compound"]), ("tyre_age", age), ("race", test["race_id"])):
        tables = [breakdown(test, Y, P, labels).assign(model=name) for name, P in preds.items()]
        out[key] = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
    return out


def plot_error_analysis(
    analysis: dict[str, pd.DataFrame],
    Y: np.ndarray,
    best_pred: np.ndarray,
    best_name: str,
    importance: pd.Series | None,
    path: Path,
) -> None:
    """Four-panel diagnostic plot: horizon decay, tyre-age slice, parity scatter, feature importance."""
    fig, ax = plt.subplots(2, 2, figsize=(12, 9))

    horizon = analysis["horizon"]
    for name, g in horizon.groupby("model", sort=False):
        ax[0, 0].plot(g["horizon"], g["mae"], marker="o", label=name)
    ax[0, 0].set(
        title="Error grows with forecast distance",
        xlabel="laps ahead",
        ylabel="MAE (s)",
        xticks=range(1, int(horizon["horizon"].max()) + 1) if len(horizon) else range(1, 6),
    )
    ax[0, 0].grid(alpha=0.25)
    ax[0, 0].legend(fontsize=8)

    order = [str(i) for i in pd.IntervalIndex.from_breaks(AGE_BINS)]
    for name, g in analysis["tyre_age"].groupby("model", sort=False):
        g = g.set_index("group").reindex(order)
        ax[0, 1].plot(range(len(order)), g["mae"].to_numpy(), marker="o", label=name)
    ax[0, 1].set(
        title="Error by tyre age",
        xlabel="tyre life (laps)",
        ylabel="MAE (s)",
        xticks=range(len(order)),
    )
    ax[0, 1].set_xticklabels([o.replace("(", "").replace("]", "").replace(", ", "-") for o in order])
    ax[0, 1].grid(alpha=0.25)
    if len(analysis["tyre_age"]):
        ax[0, 1].legend(fontsize=8)

    h = Y.shape[1] - 1
    ok = np.isfinite(Y[:, h]) & np.isfinite(best_pred[:, h])
    if ok.any():
        ax[1, 0].scatter(Y[ok, h], best_pred[ok, h], s=6, alpha=0.28)
        lim = float(np.nanpercentile(np.abs(Y[ok, h]), 99.5))
        lim = lim if np.isfinite(lim) and lim > 0 else 1.0
        ax[1, 0].plot([-lim, lim], [-lim, lim], "k--", lw=1)
        ax[1, 0].set(xlim=(-lim, lim), ylim=(-lim, lim))
    ax[1, 0].set(
        title=f"{best_name}: predicted vs actual, lap +{h + 1}",
        xlabel="actual delta (s)",
        ylabel="predicted delta (s)",
    )
    ax[1, 0].grid(alpha=0.25)

    if importance is not None and len(importance):
        top = importance.head(10)[::-1]
        ax[1, 1].barh(top.index, top.to_numpy())
        ax[1, 1].set(title="Top input drivers (classical importance)", xlabel="importance")
        ax[1, 1].grid(axis="x", alpha=0.25)
    else:
        # Fallback: residual distribution for neural models without linear/tree importances.
        if ok.any():
            resid = best_pred[ok, h] - Y[ok, h]
            ax[1, 1].hist(resid, bins=35, alpha=0.8, color="tab:blue")
            ax[1, 1].axvline(0.0, color="k", ls="--", lw=1)
            ax[1, 1].set(
                title=f"{best_name}: lap +{h + 1} residual distribution",
                xlabel="predicted - actual (s)",
                ylabel="count",
            )
            ax[1, 1].grid(alpha=0.25)
        else:
            ax[1, 1].axis("off")

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_model_comparison(
    summary: pd.DataFrame,
    analysis: dict[str, pd.DataFrame],
    test_df: pd.DataFrame,
    Y: np.ndarray,
    preds: dict[str, np.ndarray],
    path: Path,
) -> None:
    """Four-panel head-to-head comparison across Classical, NumPy MLP, and DL Sequence models."""
    fig, ax = plt.subplots(2, 2, figsize=(13, 9.5))

    # 1. Cumulative 5-lap MAE with 95 % bootstrapped CI error bars.
    models = list(summary.index)
    vals = summary["cum5_mae"].to_numpy(dtype=float)
    y_pos = np.arange(len(models))
    colors = [
        "tab:gray" if m == "persistence" else
        "tab:blue" if m in ("ridge", "xgboost") else
        "tab:orange" if "mlp" in m else
        "tab:green"
        for m in models
    ]
    ax[0, 0].barh(y_pos, vals, color=colors, alpha=0.88)
    if {"cum5_ci_lo", "cum5_ci_hi"}.issubset(summary.columns):
        lo = np.maximum(0.0, vals - summary["cum5_ci_lo"].to_numpy(dtype=float))
        hi = np.maximum(0.0, summary["cum5_ci_hi"].to_numpy(dtype=float) - vals)
        ax[0, 0].errorbar(vals, y_pos, xerr=[lo, hi], fmt="none", ecolor="black", capsize=4, lw=1.2)
    ax[0, 0].set_yticks(y_pos)
    ax[0, 0].set_yticklabels(models)
    ax[0, 0].invert_yaxis()
    ax[0, 0].set(title="Cumulative 5-lap MAE (with 95% bootstrap CI)", xlabel="Cumulative MAE (s)")
    ax[0, 0].grid(axis="x", alpha=0.25)

    # 2. Per-horizon MAE (+1 .. +5)
    horizon = analysis["horizon"]
    for name, g in horizon.groupby("model", sort=False):
        lw = 2.4 if name in ("numpy_mlp", "seq_cnn", "seq_gru") else 1.6
        ls = "--" if name == "persistence" else "-"
        ax[0, 1].plot(g["horizon"], g["mae"], marker="o", lw=lw, ls=ls, label=name)
    ax[0, 1].set(
        title="Multi-horizon MAE (+1 to +5 laps)",
        xlabel="laps ahead",
        ylabel="MAE (s)",
        xticks=range(1, Y.shape[1] + 1),
    )
    ax[0, 1].grid(alpha=0.25)
    ax[0, 1].legend(fontsize=8)

    # 3. Compound breakdown (SOFT / MEDIUM / HARD)
    comp_df = analysis.get("compound", pd.DataFrame())
    if not comp_df.empty:
        piv = comp_df.pivot(index="group", columns="model", values="mae")
        piv = piv.reindex([c for c in ("SOFT", "MEDIUM", "HARD") if c in piv.index])
        piv.plot(kind="bar", ax=ax[1, 0], width=0.78)
        ax[1, 0].set(title="MAE by dry tyre compound", xlabel="compound", ylabel="MAE (s)")
        ax[1, 0].tick_params(axis="x", rotation=0)
        ax[1, 0].grid(axis="y", alpha=0.25)
        ax[1, 0].legend(fontsize=7)
    else:
        ax[1, 0].axis("off")

    # 4. Mean predicted vs actual 5-lap degradation curve on worn tyres (TyreLife >= 12)
    full = np.isfinite(Y).all(axis=1)
    worn = full & (test_df["TyreLife"].to_numpy(dtype=float) >= 12.0)
    mask = worn if worn.sum() >= 20 else full
    if mask.any():
        h_axis = np.arange(1, Y.shape[1] + 1)
        ax[1, 1].plot(h_axis, Y[mask].mean(axis=0), "ko-", lw=2.6, label="Actual mean curve")
        for name, P in preds.items():
            if name == "persistence":
                continue
            ax[1, 1].plot(h_axis, P[mask].mean(axis=0), marker="s", lw=1.8, label=name)
        ax[1, 1].set(
            title="Mean 5-lap degradation trajectory (worn tyres)",
            xlabel="laps ahead",
            ylabel="pace delta vs current pace (s)",
            xticks=h_axis,
        )
        ax[1, 1].grid(alpha=0.25)
        ax[1, 1].legend(fontsize=8)
    else:
        ax[1, 1].axis("off")

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_training_curves(histories: dict[str, dict[str, list[float]]], path: Path) -> None:
    """Plot epoch-by-epoch train/validation loss and learning-rate schedules for neural models."""
    valid = {k: v for k, v in histories.items() if v and len(v.get("train_loss", [])) > 0}
    if not valid:
        return
    n = len(valid)
    fig, axes = plt.subplots(2, n, figsize=(5.5 * n, 6.8), squeeze=False)
    for col, (name, hist) in enumerate(valid.items()):
        epochs = np.arange(1, len(hist["train_loss"]) + 1)
        ax_loss = axes[0, col]
        ax_loss.plot(epochs, hist["train_loss"], label="train loss", lw=1.8)
        if hist.get("val_loss"):
            ax_loss.plot(epochs[: len(hist["val_loss"])], hist["val_loss"], label="val loss", lw=1.8)
        if hist.get("val_mae"):
            best_ep = int(np.argmin(hist["val_mae"])) + 1
            ax_loss.axvline(best_ep, color="tab:green", ls="--", lw=1.2, label=f"best ep {best_ep}")
        ax_loss.set(title=f"{name}: convergence", xlabel="epoch", ylabel="loss")
        ax_loss.grid(alpha=0.25)
        ax_loss.legend(fontsize=8)

        ax_lr = axes[1, col]
        if hist.get("lr"):
            ax_lr.plot(epochs[: len(hist["lr"])], hist["lr"], color="tab:purple", lw=1.8)
            ax_lr.set_yscale("log")
        ax_lr.set(title=f"{name}: learning rate schedule", xlabel="epoch", ylabel="learning rate")
        ax_lr.grid(alpha=0.25)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
