"""Differentiable activation layers built from scratch in NumPy."""
from __future__ import annotations

import numpy as np

from .layers import Layer


def _stable_sigmoid(x: np.ndarray) -> np.ndarray:
    """Overflow-safe logistic sigmoid ``1 / (1 + exp(-x))``."""
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    exp_x = np.exp(x[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return out


class Sigmoid(Layer):
    """Logistic sigmoid activation: ``s(x) = 1 / (1 + e^-x)``, ``s'(x) = s(x)(1 - s(x))``."""

    def __init__(self) -> None:
        super().__init__()
        self._out: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._out = _stable_sigmoid(x)
        return self._out

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        if self._out is None:
            raise RuntimeError("backward() called before forward()")
        return np.asarray(grad_output, dtype=np.float64) * self._out * (1.0 - self._out)


class Tanh(Layer):
    """Hyperbolic tangent activation: ``tanh'(x) = 1 - tanh(x)^2``."""

    def __init__(self) -> None:
        super().__init__()
        self._out: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._out = np.tanh(np.asarray(x, dtype=np.float64))
        return self._out

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        if self._out is None:
            raise RuntimeError("backward() called before forward()")
        return np.asarray(grad_output, dtype=np.float64) * (1.0 - self._out ** 2)


class ReLU(Layer):
    """Rectified Linear Unit: ``max(0, x)``."""

    def __init__(self) -> None:
        super().__init__()
        self._mask: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        self._mask = (x > 0.0).astype(np.float64)
        return x * self._mask

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        if self._mask is None:
            raise RuntimeError("backward() called before forward()")
        return np.asarray(grad_output, dtype=np.float64) * self._mask


class LeakyReLU(Layer):
    """Leaky ReLU: ``x`` if ``x > 0`` else ``alpha * x``."""

    def __init__(self, alpha: float = 0.01) -> None:
        super().__init__()
        self.alpha = float(alpha)
        self._x: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._x = np.asarray(x, dtype=np.float64)
        return np.where(self._x > 0.0, self._x, self.alpha * self._x)

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        if self._x is None:
            raise RuntimeError("backward() called before forward()")
        slope = np.where(self._x > 0.0, 1.0, self.alpha)
        return np.asarray(grad_output, dtype=np.float64) * slope


class SiLU(Layer):
    """Sigmoid Linear Unit (Swish): ``x * sigmoid(x)`` — smooth everywhere."""

    def __init__(self) -> None:
        super().__init__()
        self._x: np.ndarray | None = None
        self._sig: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._x = np.asarray(x, dtype=np.float64)
        self._sig = _stable_sigmoid(self._x)
        return self._x * self._sig

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        if self._x is None or self._sig is None:
            raise RuntimeError("backward() called before forward()")
        deriv = self._sig * (1.0 + self._x * (1.0 - self._sig))
        return np.asarray(grad_output, dtype=np.float64) * deriv


class Linear(Layer):
    """Identity activation ``f(x) = x``."""

    def forward(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x, dtype=np.float64)

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        return np.asarray(grad_output, dtype=np.float64)


def make_activation(name: str) -> Layer:
    """Factory returning an activation layer by name."""
    key = name.strip().lower()
    if key == "relu":
        return ReLU()
    if key in ("leaky_relu", "lrelu"):
        return LeakyReLU()
    if key == "tanh":
        return Tanh()
    if key == "sigmoid":
        return Sigmoid()
    if key in ("silu", "swish"):
        return SiLU()
    if key in ("linear", "identity"):
        return Linear()
    raise ValueError(f"unknown activation {name!r}")
