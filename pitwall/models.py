"""Classical baselines for the 5-lap pace-delta forecast: persistence, Ridge, XGBoost.

All models share one interface: ``fit(X: DataFrame, Y: ndarray[n, horizon])`` and
``predict(X) -> ndarray[n, horizon]``. Targets may contain NaN when a stint ends
before the full horizon; each horizon is trained strictly on finite targets.
"""
from __future__ import annotations

import importlib.util
import logging

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from .features import TabularPreprocessor

log = logging.getLogger(__name__)


def xgboost_available() -> bool:
    """True when the optional ``xgboost`` package can be imported."""
    return importlib.util.find_spec("xgboost") is not None


class PerHorizon(BaseEstimator, RegressorMixin):
    """Direct multi-horizon wrapper: one independent regressor per forecast lap."""

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X: pd.DataFrame, Y: np.ndarray) -> "PerHorizon":
        Y = np.asarray(Y, dtype=float)
        self.models_ = []
        for h in range(Y.shape[1]):
            rows = np.flatnonzero(np.isfinite(Y[:, h]))
            if len(rows) == 0:
                self.models_.append(None)
                continue
            self.models_.append(clone(self.estimator).fit(X.iloc[rows], Y[rows, h]))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        cols = [
            np.zeros(len(X), dtype=float) if m is None else np.asarray(m.predict(X), dtype=float)
            for m in self.models_
        ]
        return np.column_stack(cols)


class Persistence(BaseEstimator, RegressorMixin):
    """Naive baseline: the next ``horizon`` laps repeat the last lap's pace delta."""

    def __init__(self, horizon: int = 5):
        self.horizon = horizon

    def fit(self, X, Y=None) -> "Persistence":
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.repeat(X[["lag_delta_0"]].to_numpy(dtype=float), self.horizon, axis=1)


def make_ridge(numeric: list[str], categorical: list[str], alpha: float) -> PerHorizon:
    return PerHorizon(
        Pipeline([
            ("prep", TabularPreprocessor(numeric, categorical, scale=True)),
            ("model", Ridge(alpha=alpha)),
        ])
    )


def make_xgb(
    numeric: list[str],
    categorical: list[str],
    max_depth: int,
    n_estimators: int,
    seed: int = 0,
) -> PerHorizon:
    if not xgboost_available():
        raise ImportError("xgboost is not installed; run `pip install xgboost` or use Ridge only")
    from xgboost import XGBRegressor

    return PerHorizon(
        Pipeline([
            ("prep", TabularPreprocessor(numeric, categorical, scale=False)),
            (
                "model",
                XGBRegressor(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    min_child_weight=10,
                    tree_method="hist",
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ])
    )


def candidates(
    numeric: list[str],
    categorical: list[str],
    seed: int = 0,
    include_xgb: bool | None = None,
) -> dict[str, dict[str, PerHorizon]]:
    """Hyper-parameter grids per classical family; winners are selected on validation."""
    grids: dict[str, dict[str, PerHorizon]] = {
        "ridge": {
            f"ridge(alpha={a})": make_ridge(numeric, categorical, a)
            for a in (0.1, 1.0, 10.0, 100.0)
        },
    }
    if include_xgb is None:
        include_xgb = xgboost_available()
    if include_xgb:
        grids["xgboost"] = {
            f"xgb(depth={d},n={n})": make_xgb(numeric, categorical, d, n, seed)
            for d in (3, 5)
            for n in (200, 400)
        }
    return grids


def masked_mae(Y: np.ndarray, P: np.ndarray) -> float:
    """MAE over all (row, horizon) entries where both target and prediction are finite."""
    ok = np.isfinite(Y) & np.isfinite(P)
    if not ok.any():
        return float("nan")
    return float(np.abs(P[ok] - Y[ok]).mean())


def fit_best(
    grid: dict[str, PerHorizon],
    X_tr: pd.DataFrame,
    Y_tr: np.ndarray,
    X_va: pd.DataFrame,
    Y_va: np.ndarray,
) -> tuple[str, PerHorizon, dict[str, float]]:
    """Fit every candidate on train and return the lowest-validation-MAE winner."""
    scores: dict[str, float] = {}
    for name, model in grid.items():
        try:
            scores[name] = masked_mae(Y_va, model.fit(X_tr, Y_tr).predict(X_va))
        except Exception as exc:
            log.warning("candidate %s failed and was skipped: %s", name, exc)
    if not scores:
        raise RuntimeError("every candidate model failed to fit")
    best = min(scores, key=lambda k: (np.isnan(scores[k]), scores[k]))
    return best, grid[best], scores


def feature_importance(model: PerHorizon) -> pd.Series:
    """Mean tree importance (XGBoost) or mean |coef| (Ridge) across forecast horizons."""
    per_h: list[pd.Series] = []
    for m in getattr(model, "models_", []):
        if m is None:
            continue
        names = m.named_steps["prep"].get_feature_names_out()
        est = m.named_steps["model"]
        if hasattr(est, "feature_importances_"):
            vals = np.asarray(est.feature_importances_, dtype=float)
        elif hasattr(est, "coef_"):
            vals = np.abs(np.ravel(est.coef_)).astype(float)
        else:
            continue
        per_h.append(pd.Series(vals, index=[str(n).split("__", 1)[-1] for n in names]))
    if not per_h:
        return pd.Series(dtype=float)
    return pd.concat(per_h, axis=1).mean(axis=1).sort_values(ascending=False)


def count_parameters(model) -> int:
    """Approximate scalar parameter count for operational trade-off reporting."""
    if hasattr(model, "num_parameters"):
        return int(model.num_parameters())
    if hasattr(model, "models_"):
        total = 0
        for m in model.models_:
            if m is None:
                continue
            est = m.named_steps.get("model") if hasattr(m, "named_steps") else m
            if hasattr(est, "coef_"):
                total += int(np.size(est.coef_)) + int(np.size(getattr(est, "intercept_", 0)))
            elif hasattr(est, "get_booster"):
                try:
                    total += int(len(est.get_booster().trees_to_dataframe()))
                except Exception:
                    pass
        return total
    return 0
