"""Optimizers, gradient clipping, and learning-rate schedulers from scratch in NumPy."""
from __future__ import annotations

from abc import ABC, abstractmethod
import math

import numpy as np

from .layers import Parameter


def clip_grad_norm(params: list[Parameter], max_norm: float | None) -> float:
    """Clip global L2 gradient norm in-place; returns the pre-clip norm."""
    if not params:
        return 0.0
    total_sq = sum(float((p.grad ** 2).sum()) for p in params)
    norm = math.sqrt(total_sq)
    if max_norm is not None and max_norm > 0.0 and norm > max_norm:
        scale = max_norm / (norm + 1e-12)
        for p in params:
            p.grad *= scale
    return norm


class Optimizer(ABC):
    """Base interface for parameter update rules."""

    def __init__(self, params: list[Parameter], lr: float, weight_decay: float = 0.0) -> None:
        self.params = list(params)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad.fill(0.0)

    @abstractmethod
    def step(self) -> None:
        """Apply one parameter update using current ``p.grad`` values."""


class SGD(Optimizer):
    """Stochastic Gradient Descent with classical momentum and optional L2 weight decay."""

    def __init__(
        self,
        params: list[Parameter],
        lr: float = 1e-2,
        momentum: float = 0.9,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(params, lr=lr, weight_decay=weight_decay)
        self.momentum = float(momentum)
        self._v = [np.zeros_like(p.value) for p in self.params]

    def step(self) -> None:
        for p, v in zip(self.params, self._v):
            g = p.grad
            if self.weight_decay > 0.0 and p.decay:
                g = g + self.weight_decay * p.value
            if self.momentum > 0.0:
                v[...] = self.momentum * v + g
                p.value -= self.lr * v
            else:
                p.value -= self.lr * g


class Adam(Optimizer):
    """Adam / AdamW optimizer with bias-corrected moments and decoupled weight decay."""

    def __init__(
        self,
        params: list[Parameter],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        decoupled_wd: bool = True,
    ) -> None:
        super().__init__(params, lr=lr, weight_decay=weight_decay)
        self.beta1 = float(betas[0])
        self.beta2 = float(betas[1])
        self.eps = float(eps)
        self.decoupled_wd = bool(decoupled_wd)
        self._t = 0
        self._m = [np.zeros_like(p.value) for p in self.params]
        self._v = [np.zeros_like(p.value) for p in self.params]

    def step(self) -> None:
        self._t += 1
        bc1 = 1.0 - self.beta1 ** self._t
        bc2 = 1.0 - self.beta2 ** self._t

        for p, m, v in zip(self.params, self._m, self._v):
            g = p.grad
            if self.weight_decay > 0.0 and p.decay:
                if self.decoupled_wd:
                    p.value *= 1.0 - self.lr * self.weight_decay
                else:
                    g = g + self.weight_decay * p.value

            m[...] = self.beta1 * m + (1.0 - self.beta1) * g
            v[...] = self.beta2 * v + (1.0 - self.beta2) * (g * g)

            m_hat = m / bc1
            v_hat = v / bc2
            p.value -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


# --------------------------------------------------------------------------- #
# Learning-rate schedulers
# --------------------------------------------------------------------------- #
class StepLR:
    """Multiply learning rate by ``gamma`` every ``step_size`` epochs."""

    def __init__(self, optimizer: Optimizer, step_size: int, gamma: float = 0.5) -> None:
        self.optimizer = optimizer
        self.step_size = max(1, int(step_size))
        self.gamma = float(gamma)
        self.base_lr = optimizer.lr
        self.epoch = 0

    def step(self, metric: float | None = None) -> float:
        self.epoch += 1
        if self.epoch % self.step_size == 0:
            self.optimizer.lr *= self.gamma
        return self.optimizer.lr


class CosineAnnealingLR:
    """Smooth cosine decay from initial ``lr`` down to ``eta_min`` over ``t_max`` epochs."""

    def __init__(self, optimizer: Optimizer, t_max: int, eta_min: float = 1e-5) -> None:
        self.optimizer = optimizer
        self.t_max = max(1, int(t_max))
        self.eta_min = float(eta_min)
        self.base_lr = optimizer.lr
        self.epoch = 0

    def step(self, metric: float | None = None) -> float:
        self.epoch += 1
        progress = min(self.epoch, self.t_max) / self.t_max
        self.optimizer.lr = self.eta_min + 0.5 * (self.base_lr - self.eta_min) * (
            1.0 + math.cos(math.pi * progress)
        )
        return self.optimizer.lr


class ReduceLROnPlateau:
    """Decay learning rate by ``factor`` when validation metric stops improving."""

    def __init__(
        self,
        optimizer: Optimizer,
        factor: float = 0.5,
        patience: int = 5,
        min_lr: float = 1e-6,
        min_delta: float = 1e-4,
    ) -> None:
        self.optimizer = optimizer
        self.factor = float(factor)
        self.patience = max(1, int(patience))
        self.min_lr = float(min_lr)
        self.min_delta = float(min_delta)
        self.best: float = float("inf")
        self.bad_epochs: int = 0

    def step(self, metric: float | None = None) -> float:
        if metric is None or not np.isfinite(metric):
            return self.optimizer.lr
        if metric < self.best - self.min_delta:
            self.best = float(metric)
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
            if self.bad_epochs >= self.patience:
                self.optimizer.lr = max(self.min_lr, self.optimizer.lr * self.factor)
                self.bad_epochs = 0
        return self.optimizer.lr
