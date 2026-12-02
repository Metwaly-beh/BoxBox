"""Small trainable NumPy layers used by the Part 2 forecasters."""
from __future__ import annotations

import numpy as np


class Dense:
    """Fully connected layer y = x @ W + b."""

    def __init__(self, n_in: int, n_out: int, rng: np.random.Generator | None = None):
        rng = np.random.default_rng() if rng is None else rng
        self.W = rng.normal(0.0, np.sqrt(2.0 / max(n_in, 1)), (n_in, n_out))
        self.b = np.zeros(n_out, dtype=float)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self.x: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.x = np.asarray(x, dtype=float)
        return self.x @ self.W + self.b

    def backward(self, grad: np.ndarray) -> np.ndarray:
        grad = np.asarray(grad, dtype=float)
        self.dW = self.x.T @ grad
        self.db = grad.sum(axis=0)
        return grad @ self.W.T

    def parameters(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return [(self.W, self.dW), (self.b, self.db)]


class Conv1D:
    """1D temporal convolution over channels-last sequences of shape (batch, length, channels)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        padding: int | tuple[int, int] = 0,
        rng: np.random.Generator | None = None,
    ):
        rng = np.random.default_rng() if rng is None else rng
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.padding = (padding, padding) if isinstance(padding, int) else tuple(padding)
        fan_in = max(kernel_size * in_channels, 1)
        self.W = rng.normal(0.0, np.sqrt(2.0 / fan_in), (kernel_size, in_channels, out_channels))
        self.b = np.zeros(out_channels, dtype=float)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self._cols: np.ndarray | None = None
        self._shape: tuple[int, int, int, int] | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        batch, length, _ = x.shape
        pad_left, pad_right = self.padding
        if pad_left or pad_right:
            x_pad = np.pad(x, ((0, 0), (pad_left, pad_right), (0, 0)))
        else:
            x_pad = x
        l_pad = x_pad.shape[1]
        l_out = l_pad - self.kernel_size + 1
        if l_out <= 0:
            raise ValueError(f"Input length {l_pad} (after padding) is smaller than kernel_size {self.kernel_size}")

        windows = np.lib.stride_tricks.sliding_window_view(x_pad, self.kernel_size, axis=1)
        # windows shape: (batch, l_out, in_channels, kernel_size) -> (batch * l_out, kernel_size * in_channels)
        cols = np.ascontiguousarray(windows.transpose(0, 1, 3, 2)).reshape(
            batch * l_out, self.kernel_size * self.in_channels
        )
        w_2d = self.W.reshape(self.kernel_size * self.in_channels, self.out_channels)
        out = (cols @ w_2d).reshape(batch, l_out, self.out_channels) + self.b
        self._cols = cols
        self._shape = (batch, length, l_out, l_pad)
        return out

    def backward(self, grad: np.ndarray) -> np.ndarray:
        grad = np.asarray(grad, dtype=float)
        batch, length, l_out, l_pad = self._shape
        grad_2d = grad.reshape(batch * l_out, self.out_channels)
        self.db = grad_2d.sum(axis=0)
        self.dW = (self._cols.T @ grad_2d).reshape(self.W.shape)

        w_2d = self.W.reshape(self.kernel_size * self.in_channels, self.out_channels)
        dcols = (grad_2d @ w_2d.T).reshape(batch, l_out, self.kernel_size, self.in_channels)
        dx_pad = np.zeros((batch, l_pad, self.in_channels), dtype=float)
        for k in range(self.kernel_size):
            dx_pad[:, k : k + l_out, :] += dcols[:, :, k, :]

        pad_left, _ = self.padding
        return dx_pad[:, pad_left : pad_left + length, :]

    def parameters(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return [(self.W, self.dW), (self.b, self.db)]
