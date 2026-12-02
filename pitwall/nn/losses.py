"""NaN-aware multi-horizon regression losses built from scratch in NumPy.

Because a stint can end before all 5 forecast horizons are observed, targets ``y_true``
contain ``NaN`` entries. Every loss automatically masks non-finite entries so missing
targets contribute zero loss and zero gradient.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


def _resolve_mask(
    y_true: np.ndarray,
    mask: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    finite = np.isfinite(y_true)
    valid = finite if mask is None else (finite & np.asarray(mask, dtype=bool))
    safe_true = np.where(valid, y_true, 0.0)
    return valid, safe_true, float(valid.sum())


class Loss(ABC):
    """Base interface for differentiable masked regression losses."""

    @abstractmethod
    def forward(self, y_pred: np.ndarray, y_true: np.ndarray, mask: np.ndarray | None = None) -> float:
        """Compute scalar mean loss over all valid entries."""

    @abstractmethod
    def backward(self, y_pred: np.ndarray, y_true: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        """Compute analytical gradient ``dL / dy_pred`` matching ``y_pred.shape``."""


class MSELoss(Loss):
    """Mean Squared Error: ``mean((y_pred - y_true)^2)`` over valid targets."""

    def forward(self, y_pred: np.ndarray, y_true: np.ndarray, mask: np.ndarray | None = None) -> float:
        y_pred = np.asarray(y_pred, dtype=np.float64)
        valid, safe_true, count = _resolve_mask(y_true, mask)
        if count == 0.0:
            return 0.0
        diff = np.where(valid, y_pred - safe_true, 0.0)
        return float((diff ** 2).sum() / count)

    def backward(self, y_pred: np.ndarray, y_true: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        y_pred = np.asarray(y_pred, dtype=np.float64)
        valid, safe_true, count = _resolve_mask(y_true, mask)
        if count == 0.0:
            return np.zeros_like(y_pred)
        diff = np.where(valid, y_pred - safe_true, 0.0)
        return (2.0 / count) * diff


class MAELoss(Loss):
    """Mean Absolute Error (L1): ``mean(|y_pred - y_true|)`` over valid targets."""

    def forward(self, y_pred: np.ndarray, y_true: np.ndarray, mask: np.ndarray | None = None) -> float:
        y_pred = np.asarray(y_pred, dtype=np.float64)
        valid, safe_true, count = _resolve_mask(y_true, mask)
        if count == 0.0:
            return 0.0
        diff = np.where(valid, y_pred - safe_true, 0.0)
        return float(np.abs(diff).sum() / count)

    def backward(self, y_pred: np.ndarray, y_true: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        y_pred = np.asarray(y_pred, dtype=np.float64)
        valid, safe_true, count = _resolve_mask(y_true, mask)
        if count == 0.0:
            return np.zeros_like(y_pred)
        diff = np.where(valid, y_pred - safe_true, 0.0)
        return np.where(valid, np.sign(diff) / count, 0.0)


class HuberLoss(Loss):
    """Smooth L1 / Huber loss: quadratic for ``|err| <= delta``, linear outside.

    Combines MSE's smooth gradients near zero with MAE's robustness to traffic or
    lock-up spikes in F1 lap times.
    """

    def __init__(self, delta: float = 1.0) -> None:
        if delta <= 0.0:
            raise ValueError(f"Huber delta must be > 0, got {delta}")
        self.delta = float(delta)

    def forward(self, y_pred: np.ndarray, y_true: np.ndarray, mask: np.ndarray | None = None) -> float:
        y_pred = np.asarray(y_pred, dtype=np.float64)
        valid, safe_true, count = _resolve_mask(y_true, mask)
        if count == 0.0:
            return 0.0
        abs_diff = np.where(valid, np.abs(y_pred - safe_true), 0.0)
        quad = np.minimum(abs_diff, self.delta)
        lin = abs_diff - quad
        loss_elem = np.where(valid, 0.5 * quad ** 2 + self.delta * lin, 0.0)
        return float(loss_elem.sum() / count)

    def backward(self, y_pred: np.ndarray, y_true: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        y_pred = np.asarray(y_pred, dtype=np.float64)
        valid, safe_true, count = _resolve_mask(y_true, mask)
        if count == 0.0:
            return np.zeros_like(y_pred)
        diff = np.where(valid, y_pred - safe_true, 0.0)
        return np.where(valid, np.clip(diff, -self.delta, self.delta) / count, 0.0)


def make_loss(name: str, delta: float = 1.0) -> Loss:
    """Factory returning a loss object by name."""
    key = name.strip().lower()
    if key == "mse":
        return MSELoss()
    if key in ("mae", "l1"):
        return MAELoss()
    if key in ("huber", "smooth_l1"):
        return HuberLoss(delta=delta)
    raise ValueError(f"unknown loss {name!r}")
