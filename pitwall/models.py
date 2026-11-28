"""Classical baselines for the 5-lap pace-delta forecast: persistence, Ridge, XGBoost.

All models share one interface: `fit(X: DataFrame, Y: ndarray[n, horizon])` and
`predict(X) -> ndarray[n, horizon]`. Targets may contain NaN (stint ends before the
horizon); each horizon is trained on the rows where its target exists.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class PerHorizon(BaseEstimator, RegressorMixin):
    """Direct multi-horizon strategy: one independent regressor per forecast lap."""

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X: pd.DataFrame, Y: np.ndarray):
        self.models_ = []
        for h in range(Y.shape[1]):
            rows = np.flatnonzero(np.isfinite(Y[:, h]))
            self.models_.append(clone(self.estimator).fit(X.iloc[rows], Y[rows, h]))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.column_stack([m.predict(X) for m in self.models_])


class Persistence(BaseEstimator, RegressorMixin):
    """Naive baseline: the next laps repeat the last lap's pace (relative to the smoothed pace)."""

    def __init__(self, horizon: int = 5):
        self.horizon = horizon

    def fit(self, X, Y=None):
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.repeat(X[["lag_delta_0"]].to_numpy(dtype=float), self.horizon, axis=1)


def _preprocessor(numeric: list[str], categorical: list[str], scale: bool) -> ColumnTransformer:
    steps = [SimpleImputer(strategy="median", keep_empty_features=True)]
    if scale:
        steps.append(StandardScaler())
    return ColumnTransformer([
        ("num", make_pipeline(*steps), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
    ])


def make_ridge(numeric, categorical, alpha: float) -> PerHorizon:
    return PerHorizon(Pipeline([
        ("prep", _preprocessor(numeric, categorical, scale=True)),
        ("model", Ridge(alpha=alpha)),
    ]))


def make_xgb(numeric, categorical, max_depth: int, n_estimators: int, seed: int = 0) -> PerHorizon:
    from xgboost import XGBRegressor

    return PerHorizon(Pipeline([
        ("prep", _preprocessor(numeric, categorical, scale=False)),
        ("model", XGBRegressor(
            n_estimators=n_estimators, max_depth=max_depth, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=10,
            tree_method="hist", random_state=seed, n_jobs=-1,
        )),
    ]))


def candidates(numeric, categorical, seed: int = 0) -> dict[str, dict[str, PerHorizon]]:
    """Small hyper-parameter grids per model family; the winner of each is chosen on validation."""
    return {
        "ridge": {f"ridge(alpha={a})": make_ridge(numeric, categorical, a) for a in (0.1, 1.0, 10.0, 100.0)},
        "xgboost": {f"xgb(depth={d},n={n})": make_xgb(numeric, categorical, d, n, seed)
                    for d in (3, 5) for n in (200, 400)},
    }


def masked_mae(Y: np.ndarray, P: np.ndarray) -> float:
    """MAE over all (row, horizon) cells where the target exists."""
    ok = np.isfinite(Y)
    return float(np.abs(P[ok] - Y[ok]).mean())


def fit_best(grid: dict[str, PerHorizon], X_tr, Y_tr, X_va, Y_va) -> tuple[str, PerHorizon, dict[str, float]]:
    """Fit every candidate on train, pick the lowest validation MAE."""
    scores = {}
    for name, model in grid.items():
        scores[name] = masked_mae(Y_va, model.fit(X_tr, Y_tr).predict(X_va))
    best = min(scores, key=scores.get)
    return best, grid[best], scores


def feature_importance(model: PerHorizon) -> pd.Series:
    """Mean tree importance across horizons (XGBoost) or mean |coef| (Ridge), by input feature."""
    per_h = []
    for m in model.models_:
        names = m.named_steps["prep"].get_feature_names_out()
        est = m.named_steps["model"]
        vals = est.feature_importances_ if hasattr(est, "feature_importances_") else np.abs(est.coef_)
        per_h.append(pd.Series(vals, index=[n.split("__", 1)[1] for n in names]))
    return pd.concat(per_h, axis=1).mean(axis=1).sort_values(ascending=False)
