"""Core neural network layers built from scratch in NumPy.

Includes Dense, vectorized causal/valid Conv1D (im2col / sliding_window_view),
LayerNorm, inverted Dropout, and Sequential container with checkpointing.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class Parameter:
    """Trainable tensor paired with its analytical gradient."""

    value: np.ndarray
    grad: np.ndarray
    name: str = ""
    decay: bool = True  # Apply weight decay to weights/kernels only (never biases or norm params).


class Layer(ABC):
    """Base interface for every differentiable module."""

    def __init__(self) -> None:
        self.training: bool = True

    @abstractmethod
    def forward(self, x: np.ndarray) -> np.ndarray:
        """Compute forward activations and cache intermediate values for backprop."""

    @abstractmethod
    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """Propagate ``dL/d(output)`` backwards, filling parameter grads and returning ``dL/dx``."""

    def parameters(self) -> list[Parameter]:
        return []

    def train(self) -> "Layer":
        self.training = True
        return self

    def eval(self) -> "Layer":
        self.training = False
        return self


class Dense(Layer):
    """Fully-connected linear layer: ``Y = X @ W + b``.

    For a batch ``X`` of shape ``(B, in_features)``:
        forward:   Y  = X @ W + b
        backward:  dW = X.T @ dY
                   db = sum(dY, axis=0)
                   dX = dY @ W.T
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        init: str = "he",
        seed: int | None = None,
        name: str = "dense",
    ) -> None:
        super().__init__()
        rng = np.random.default_rng(seed)
        if init == "he":
            std = np.sqrt(2.0 / max(in_features, 1))
        elif init == "xavier":
            std = np.sqrt(2.0 / max(in_features + out_features, 1))
        elif init == "small":
            std = 0.01
        else:
            raise ValueError(f"unknown weight init {init!r}; choose 'he', 'xavier', or 'small'")

        w_val = rng.normal(0.0, std, size=(in_features, out_features)).astype(np.float64)
        b_val = np.zeros(out_features, dtype=np.float64)
        self.W = Parameter(w_val, np.zeros_like(w_val), name=f"{name}.W", decay=True)
        self.b = Parameter(b_val, np.zeros_like(b_val), name=f"{name}.b", decay=False)
        self._x: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._x = np.asarray(x, dtype=np.float64)
        return self._x @ self.W.value + self.b.value

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        if self._x is None:
            raise RuntimeError("backward() called before forward()")
        dy = np.asarray(grad_output, dtype=np.float64)
        self.W.grad[...] = self._x.T @ dy
        self.b.grad[...] = dy.sum(axis=0)
        return dy @ self.W.value.T

    def parameters(self) -> list[Parameter]:
        return [self.W, self.b]


class Conv1D(Layer):
    """Vectorized 1D temporal convolution over channels-last sequences ``(B, L, C)``.

    Supports valid padding (``0``), symmetric padding (``int``), or strictly causal
    left-only padding ``(kernel_size - 1, 0)``. Implemented via ``sliding_window_view``
    im2col GEMM so both forward and backward passes run purely in BLAS/NumPy.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        padding: int | tuple[int, int] = 0,
        init: str = "he",
        seed: int | None = None,
        name: str = "conv1d",
    ) -> None:
        super().__init__()
        rng = np.random.default_rng(seed)
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = int(kernel_size)
        self.padding: tuple[int, int] = (
            (int(padding), int(padding)) if isinstance(padding, int) else (int(padding[0]), int(padding[1]))
        )
        fan_in = max(self.kernel_size * self.in_channels, 1)
        if init == "he":
            std = np.sqrt(2.0 / fan_in)
        elif init == "xavier":
            std = np.sqrt(2.0 / max(fan_in + self.out_channels, 1))
        else:
            std = 0.01

        w_val = rng.normal(0.0, std, size=(self.kernel_size, self.in_channels, self.out_channels)).astype(np.float64)
        b_val = np.zeros(self.out_channels, dtype=np.float64)
        self.W = Parameter(w_val, np.zeros_like(w_val), name=f"{name}.W", decay=True)
        self.b = Parameter(b_val, np.zeros_like(b_val), name=f"{name}.b", decay=False)
        self._cols: np.ndarray | None = None
        self._shape: tuple[int, int, int, int] | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        batch, length, _ = x.shape
        pad_left, pad_right = self.padding
        x_pad = np.pad(x, ((0, 0), (pad_left, pad_right), (0, 0))) if (pad_left or pad_right) else x
        l_pad = x_pad.shape[1]
        l_out = l_pad - self.kernel_size + 1
        if l_out <= 0:
            raise ValueError(f"input length {l_pad} (after padding) < kernel_size {self.kernel_size}")

        windows = np.lib.stride_tricks.sliding_window_view(x_pad, self.kernel_size, axis=1)
        cols = np.ascontiguousarray(windows.transpose(0, 1, 3, 2)).reshape(
            batch * l_out, self.kernel_size * self.in_channels
        )
        w_2d = self.W.value.reshape(self.kernel_size * self.in_channels, self.out_channels)
        out = (cols @ w_2d).reshape(batch, l_out, self.out_channels) + self.b.value
        self._cols = cols
        self._shape = (batch, length, l_out, l_pad)
        return out

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        if self._cols is None or self._shape is None:
            raise RuntimeError("backward() called before forward()")
        dy = np.asarray(grad_output, dtype=np.float64)
        batch, length, l_out, l_pad = self._shape
        dy_2d = dy.reshape(batch * l_out, self.out_channels)

        self.b.grad[...] = dy_2d.sum(axis=0)
        self.W.grad[...] = (self._cols.T @ dy_2d).reshape(self.W.value.shape)

        w_2d = self.W.value.reshape(self.kernel_size * self.in_channels, self.out_channels)
        dcols = (dy_2d @ w_2d.T).reshape(batch, l_out, self.kernel_size, self.in_channels)
        dx_pad = np.zeros((batch, l_pad, self.in_channels), dtype=np.float64)
        for k in range(self.kernel_size):
            dx_pad[:, k : k + l_out, :] += dcols[:, :, k, :]

        pad_left, _ = self.padding
        return dx_pad[:, pad_left : pad_left + length, :]

    def parameters(self) -> list[Parameter]:
        return [self.W, self.b]


class LayerNorm(Layer):
    """Per-sample feature normalization along the last axis with learnable scale and shift.

    Works on both 2D ``(B, D)`` tabular tensors and 3D ``(B, L, C)`` sequence tensors,
    and behaves identically at any batch size (including single-lap live inference).
    """

    def __init__(self, features: int, eps: float = 1e-5, name: str = "layernorm") -> None:
        super().__init__()
        self.eps = float(eps)
        self.gamma = Parameter(
            np.ones(features, dtype=np.float64), np.zeros(features, dtype=np.float64),
            name=f"{name}.gamma", decay=False,
        )
        self.beta = Parameter(
            np.zeros(features, dtype=np.float64), np.zeros(features, dtype=np.float64),
            name=f"{name}.beta", decay=False,
        )
        self._x_hat: np.ndarray | None = None
        self._inv_std: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        mean = x.mean(axis=-1, keepdims=True)
        var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
        inv_std = 1.0 / np.sqrt(var + self.eps)
        x_hat = (x - mean) * inv_std
        self._x_hat = x_hat
        self._inv_std = inv_std
        return x_hat * self.gamma.value + self.beta.value

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        if self._x_hat is None or self._inv_std is None:
            raise RuntimeError("backward() called before forward()")
        dy = np.asarray(grad_output, dtype=np.float64)
        reduce_axes = tuple(range(dy.ndim - 1))
        self.gamma.grad[...] = (dy * self._x_hat).sum(axis=reduce_axes)
        self.beta.grad[...] = dy.sum(axis=reduce_axes)

        dx_hat = dy * self.gamma.value
        d_mean = dx_hat.mean(axis=-1, keepdims=True)
        d_dot = (dx_hat * self._x_hat).mean(axis=-1, keepdims=True)
        return self._inv_std * (dx_hat - d_mean - self._x_hat * d_dot)

    def parameters(self) -> list[Parameter]:
        return [self.gamma, self.beta]


class Dropout(Layer):
    """Inverted dropout regularization (active only in ``training=True`` mode)."""

    def __init__(self, p: float = 0.1, seed: int | None = None) -> None:
        super().__init__()
        if not 0.0 <= p < 1.0:
            raise ValueError(f"dropout probability must be in [0, 1), got {p}")
        self.p = float(p)
        self._rng = np.random.default_rng(seed)
        self._mask: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if not self.training or self.p == 0.0:
            self._mask = None
            return x
        scale = 1.0 / (1.0 - self.p)
        self._mask = (self._rng.random(x.shape) >= self.p).astype(np.float64) * scale
        return x * self._mask

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        dy = np.asarray(grad_output, dtype=np.float64)
        if self._mask is None:
            return dy
        return dy * self._mask


class LastTimestep(Layer):
    """Extract the final timestep ``x[:, -1, :]`` from a ``(B, L, C)`` sequence tensor."""

    def __init__(self) -> None:
        super().__init__()
        self._in_shape: tuple[int, ...] | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        self._in_shape = x.shape
        return x[:, -1, :]

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        if self._in_shape is None:
            raise RuntimeError("backward() called before forward()")
        dx = np.zeros(self._in_shape, dtype=np.float64)
        dx[:, -1, :] = np.asarray(grad_output, dtype=np.float64)
        return dx


class Sequential(Layer):
    """Ordered stack of layers with unified forward, backward, mode, and checkpointing."""

    def __init__(self, layers: list[Layer]) -> None:
        super().__init__()
        self.layers = list(layers)

    def forward(self, x: np.ndarray) -> np.ndarray:
        out = np.asarray(x, dtype=np.float64)
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        grad = np.asarray(grad_output, dtype=np.float64)
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def parameters(self) -> list[Parameter]:
        params: list[Parameter] = []
        for layer in self.layers:
            params.extend(layer.parameters())
        return params

    def train(self) -> "Sequential":
        self.training = True
        for layer in self.layers:
            layer.train()
        return self

    def eval(self) -> "Sequential":
        self.training = False
        for layer in self.layers:
            layer.eval()
        return self

    def state_dict(self) -> list[np.ndarray]:
        """Deep copy of all trainable parameter arrays (for early-stopping restore)."""
        return [p.value.copy() for p in self.parameters()]

    def load_state_dict(self, state: list[np.ndarray]) -> None:
        params = self.parameters()
        if len(state) != len(params):
            raise ValueError(f"state_dict length {len(state)} != parameter count {len(params)}")
        for p, arr in zip(params, state):
            p.value[...] = arr

    def num_parameters(self) -> int:
        return sum(int(p.value.size) for p in self.parameters())
