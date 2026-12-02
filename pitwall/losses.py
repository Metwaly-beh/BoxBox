"""Masked regression losses; NaN targets represent unavailable future laps."""
from __future__ import annotations

import numpy as np


def masked_mse(y: np.ndarray, pred: np.ndarray) -> float:
    mask = np.isfinite(y)
    if not np.any(mask):
        return 0.0
    return float(np.square(pred[mask] - y[mask]).mean())


def masked_mse_grad(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    mask = np.isfinite(y)
    g = np.zeros_like(pred, dtype=float)
    n = int(mask.sum())
    if n:
        g[mask] = 2.0 * (pred[mask] - y[mask]) / n
    return g


def masked_mae(y: np.ndarray, pred: np.ndarray) -> float:
    mask = np.isfinite(y)
    if not np.any(mask):
        return 0.0
    return float(np.abs(pred[mask] - y[mask]).mean())


def masked_mae_grad(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    mask = np.isfinite(y)
    g = np.zeros_like(pred, dtype=float)
    n = int(mask.sum())
    if n:
        g[mask] = np.sign(pred[mask] - y[mask]) / n
    return g


def masked_huber(y: np.ndarray, pred: np.ndarray, delta: float = 1.0) -> float:
    mask = np.isfinite(y)
    if not np.any(mask):
        return 0.0
    err = np.abs(pred[mask] - y[mask])
    quad = np.minimum(err, delta)
    lin = err - quad
    return float((0.5 * quad * quad + delta * lin).mean())


def masked_huber_grad(y: np.ndarray, pred: np.ndarray, delta: float = 1.0) -> np.ndarray:
    mask = np.isfinite(y)
    g = np.zeros_like(pred, dtype=float)
    n = int(mask.sum())
    if n:
        err = pred[mask] - y[mask]
        g[mask] = np.clip(err, -delta, delta) / n
    return g


LOSSES = {
    "mse": (masked_mse, masked_mse_grad),
    "mae": (masked_mae, masked_mae_grad),
    "huber": (masked_huber, masked_huber_grad),
}


def get_loss(name: str):
    if name not in LOSSES:
        raise ValueError(f"Unknown loss {name!r}; expected one of {tuple(LOSSES)}")
    return LOSSES[name]
