"""Parameter updates for the NumPy networks."""
from __future__ import annotations

import numpy as np


class SGD:
    """Stochastic gradient descent with optional momentum and L2 weight decay."""

    def __init__(self, lr: float = 0.01, momentum: float = 0.9, weight_decay: float = 0.0):
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.velocity: dict[int, np.ndarray] = {}

    def step(self, params: list[tuple[np.ndarray, np.ndarray]]) -> None:
        for i, (p, g) in enumerate(params):
            if g is None:
                continue
            grad = g + self.weight_decay * p if self.weight_decay else g
            v = self.velocity.get(i)
            if v is None:
                v = np.zeros_like(p)
            v = self.momentum * v + grad
            self.velocity[i] = v
            p -= self.lr * v


class Adam:
    """Adam optimizer with bias correction and optional L2 weight decay."""

    def __init__(
        self,
        lr: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0
        self.state: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def step(self, params: list[tuple[np.ndarray, np.ndarray]]) -> None:
        self.t += 1
        b1, b2 = self.beta1, self.beta2
        for i, (p, g) in enumerate(params):
            if g is None:
                continue
            grad = g + self.weight_decay * p if self.weight_decay else g
            m, v = self.state.get(i, (np.zeros_like(p), np.zeros_like(p)))
            m = b1 * m + (1.0 - b1) * grad
            v = b2 * v + (1.0 - b2) * (grad * grad)
            self.state[i] = (m, v)
            m_hat = m / (1.0 - b1 ** self.t)
            v_hat = v / (1.0 - b2 ** self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def get_optimizer(name: str, lr: float, weight_decay: float = 0.0):
    if name == "adam":
        return Adam(lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return SGD(lr=lr, weight_decay=weight_decay)
    raise ValueError(f"Unknown optimizer {name!r}; expected 'adam' or 'sgd'")
