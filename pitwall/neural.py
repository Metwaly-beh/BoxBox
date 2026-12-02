"""Dependency-light NumPy neural models with masked five-horizon training."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .activations import get_activation
from .clean import STINT_KEYS
from .layers import Conv1D, Dense
from .losses import get_loss
from .optimizers import get_optimizer


class _FeatureEncoder:
    """One-hot + training-statistics standardisation for tabular or sequence inputs."""

    def __init__(self):
        self.columns_: pd.Index | None = None
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def _to_numeric(self, X: pd.DataFrame | np.ndarray, fit: bool) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            z = pd.get_dummies(X, dummy_na=True).astype(float)
            if fit:
                self.columns_ = z.columns
            z = z.reindex(columns=self.columns_, fill_value=0.0).to_numpy(dtype=float)
        else:
            if fit:
                self.columns_ = None
            z = np.asarray(X, dtype=float)
        return z

    def fit_transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        z = self._to_numeric(X, fit=True)
        finite = np.isfinite(z)
        counts = finite.sum(axis=0)
        self.mean_ = np.divide(
            np.where(finite, z, 0.0).sum(axis=0),
            counts,
            out=np.zeros(z.shape[1], dtype=float),
            where=counts > 0,
        )
        z = np.where(finite, z, self.mean_)
        self.scale_ = z.std(axis=0)
        self.scale_[self.scale_ < 1e-8] = 1.0
        return (z - self.mean_) / self.scale_

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        z = self._to_numeric(X, fit=False)
        z = np.where(np.isfinite(z), z, self.mean_)
        return (z - self.mean_) / self.scale_


def build_stint_sequences(
    df: pd.DataFrame,
    encoder: _FeatureEncoder,
    features: list[str],
    seq_len: int,
) -> np.ndarray:
    """Build causal (N, seq_len, F + 1) stint windows aligned to the row order of `df`."""
    x_flat = encoder.transform(df[features])
    n_rows, n_feats = x_flat.shape
    seqs = np.zeros((n_rows, seq_len, n_feats + 1), dtype=float)

    work = pd.DataFrame(
        {
            **{k: df[k].to_numpy() for k in STINT_KEYS},
            "LapNumber": df["LapNumber"].to_numpy(),
            "_pos": np.arange(n_rows),
        }
    ).sort_values([*STINT_KEYS, "LapNumber"])

    for _, group in work.groupby(STINT_KEYS, sort=False):
        pos = group["_pos"].to_numpy()
        m = len(pos)
        block = np.empty((m, n_feats + 1), dtype=float)
        block[:, :n_feats] = x_flat[pos]
        block[:, n_feats] = 1.0
        padded = np.vstack([np.zeros((seq_len - 1, n_feats + 1), dtype=float), block])
        windows = np.lib.stride_tricks.sliding_window_view(padded, seq_len, axis=0)
        seqs[pos] = windows.transpose(0, 2, 1)

    return seqs


class _BaseNetwork:
    """Shared masked-loss training loop with LR decay and validation early stopping."""

    def __init__(
        self,
        epochs: int = 180,
        batch_size: int = 128,
        lr: float = 0.002,
        lr_decay: float = 0.0,
        weight_decay: float = 0.0,
        patience: int = 20,
        activation: str = "relu",
        loss: str = "mse",
        optimizer: str = "adam",
        seed: int = 42,
    ):
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.lr_decay = lr_decay
        self.weight_decay = weight_decay
        self.patience = patience
        self.activation = activation
        self.loss = loss
        self.optimizer = optimizer
        self.seed = seed

    def _init_layers(self, in_dim: int, out_dim: int, rng: np.random.Generator) -> None:
        raise NotImplementedError

    def _forward(self, x: np.ndarray, cache: bool = False) -> np.ndarray:
        raise NotImplementedError

    def _backward(self, grad: np.ndarray) -> None:
        raise NotImplementedError

    def _layers(self) -> list:
        raise NotImplementedError

    def _fit_arrays(
        self,
        x: np.ndarray,
        y: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> None:
        rng = np.random.default_rng(self.seed)
        self._init_layers(x.shape[-1], y.shape[1], rng)
        loss_fn, loss_grad_fn = get_loss(self.loss)
        opt = get_optimizer(self.optimizer, lr=self.lr, weight_decay=self.weight_decay)

        best_score = np.inf
        best_weights = None
        wait = 0
        self.best_epoch_ = 0
        self.history_: list[dict[str, float]] = []

        n_samples = len(x)
        n_batches = max(1, int(np.ceil(n_samples / self.batch_size)))

        for epoch in range(self.epochs):
            if self.lr_decay > 0.0:
                opt.lr = self.lr / (1.0 + self.lr_decay * epoch)

            order = rng.permutation(n_samples)
            for ids in np.array_split(order, n_batches):
                pred = self._forward(x[ids], cache=True)
                grad = loss_grad_fn(y[ids], pred)
                self._backward(grad)
                opt.step([p for layer in self._layers() for p in layer.parameters()])

            train_loss = loss_fn(y, self._forward(x, cache=False))
            val_loss = loss_fn(y_val, self._forward(x_val, cache=False)) if x_val is not None else np.nan
            monitor = val_loss if x_val is not None else train_loss
            self.history_.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

            if monitor < best_score - 1e-6:
                best_score = monitor
                best_weights = [(layer.W.copy(), layer.b.copy()) for layer in self._layers()]
                self.best_epoch_ = epoch
                wait = 0
            else:
                wait += 1
                if x_val is not None and self.patience > 0 and wait >= self.patience:
                    break

        if best_weights is not None:
            for layer, (w, b) in zip(self._layers(), best_weights):
                layer.W = w
                layer.b = b


class NumpyMLP(_BaseNetwork):
    """Multi-layer perceptron trained with masked multi-horizon regression."""

    def __init__(
        self,
        hidden: int | tuple[int, ...] = 64,
        epochs: int = 180,
        batch_size: int = 128,
        lr: float = 0.002,
        lr_decay: float = 0.0,
        weight_decay: float = 0.0,
        patience: int = 20,
        activation: str = "relu",
        loss: str = "mse",
        optimizer: str = "adam",
        seed: int = 42,
    ):
        super().__init__(
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            lr_decay=lr_decay,
            weight_decay=weight_decay,
            patience=patience,
            activation=activation,
            loss=loss,
            optimizer=optimizer,
            seed=seed,
        )
        self.hidden = hidden

    def _init_layers(self, in_dim: int, out_dim: int, rng: np.random.Generator) -> None:
        dims = (self.hidden,) if isinstance(self.hidden, int) else tuple(self.hidden)
        self.layers_ = [
            Dense(d_in, d_out, rng) for d_in, d_out in zip((in_dim, *dims), (*dims, out_dim))
        ]
        self._pre_acts: list[np.ndarray] = []

    def _layers(self) -> list:
        return self.layers_

    def _forward(self, x: np.ndarray, cache: bool = False) -> np.ndarray:
        act_fn, _ = get_activation(self.activation)
        if cache:
            self._pre_acts = []
        h = x
        for layer in self.layers_[:-1]:
            a = layer.forward(h)
            if cache:
                self._pre_acts.append(a)
            h = act_fn(a)
        return self.layers_[-1].forward(h)

    def _backward(self, grad: np.ndarray) -> None:
        _, act_bwd = get_activation(self.activation)
        g = self.layers_[-1].backward(grad)
        for layer, a in reversed(list(zip(self.layers_[:-1], self._pre_acts))):
            g = act_bwd(g, a)
            g = layer.backward(g)

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        Y: np.ndarray,
        X_val: pd.DataFrame | np.ndarray | None = None,
        Y_val: np.ndarray | None = None,
    ) -> "NumpyMLP":
        self.encoder_ = _FeatureEncoder()
        x = self.encoder_.fit_transform(X)
        y = np.asarray(Y, dtype=float)
        x_val = self.encoder_.transform(X_val) if X_val is not None else None
        y_val = np.asarray(Y_val, dtype=float) if Y_val is not None else None
        self._fit_arrays(x, y, x_val, y_val)
        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        return self._forward(self.encoder_.transform(X), cache=False)


class TemporalCNN(_BaseNetwork):
    """Causal 1D-CNN over the last `seq_len` laps of a driver's stint."""

    def __init__(
        self,
        channels: int = 32,
        seq_len: int = 5,
        kernel_size: int = 3,
        epochs: int = 150,
        batch_size: int = 128,
        lr: float = 0.002,
        lr_decay: float = 0.0,
        weight_decay: float = 1e-4,
        patience: int = 20,
        activation: str = "relu",
        loss: str = "mse",
        optimizer: str = "adam",
        seed: int = 42,
    ):
        super().__init__(
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            lr_decay=lr_decay,
            weight_decay=weight_decay,
            patience=patience,
            activation=activation,
            loss=loss,
            optimizer=optimizer,
            seed=seed,
        )
        self.channels = channels
        self.seq_len = seq_len
        self.kernel_size = kernel_size

    def _init_layers(self, in_dim: int, out_dim: int, rng: np.random.Generator) -> None:
        pad = (self.kernel_size - 1, 0)
        self.conv1_ = Conv1D(in_dim, self.channels, self.kernel_size, padding=pad, rng=rng)
        self.conv2_ = Conv1D(self.channels, self.channels, self.kernel_size, padding=pad, rng=rng)
        self.head_ = Dense(self.channels, out_dim, rng=rng)
        self._a1: np.ndarray | None = None
        self._a2: np.ndarray | None = None

    def _layers(self) -> list:
        return [self.conv1_, self.conv2_, self.head_]

    def _forward(self, x: np.ndarray, cache: bool = False) -> np.ndarray:
        act_fn, _ = get_activation(self.activation)
        a1 = self.conv1_.forward(x)
        h1 = act_fn(a1)
        a2 = self.conv2_.forward(h1)
        h2 = act_fn(a2)
        if cache:
            self._a1 = a1
            self._a2 = a2
        return self.head_.forward(h2[:, -1, :])

    def _backward(self, grad: np.ndarray) -> None:
        _, act_bwd = get_activation(self.activation)
        g_last = self.head_.backward(grad)
        g_seq = np.zeros_like(self._a2)
        g_seq[:, -1, :] = g_last
        g_h1 = self.conv2_.backward(act_bwd(g_seq, self._a2))
        self.conv1_.backward(act_bwd(g_h1, self._a1))

    def fit_df(
        self,
        df: pd.DataFrame,
        features: list[str],
        target_cols: list[str],
        df_val: pd.DataFrame | None = None,
    ) -> "TemporalCNN":
        self.features_ = list(features)
        self.encoder_ = _FeatureEncoder()
        self.encoder_.fit_transform(df[self.features_])

        x = build_stint_sequences(df, self.encoder_, self.features_, self.seq_len)
        y = df[target_cols].to_numpy(dtype=float)

        if df_val is not None:
            x_val = build_stint_sequences(df_val, self.encoder_, self.features_, self.seq_len)
            y_val = df_val[target_cols].to_numpy(dtype=float)
        else:
            x_val, y_val = None, None

        self._fit_arrays(x, y, x_val, y_val)
        return self

    def predict_df(self, df: pd.DataFrame) -> np.ndarray:
        seqs = build_stint_sequences(df, self.encoder_, self.features_, self.seq_len)
        return self._forward(seqs, cache=False)

    def predict_at(self, df: pd.DataFrame, idx: int, features: list[str] | None = None) -> np.ndarray:
        """Predict for a single row index using its causal stint history in `df`."""
        cols = self.features_ if features is None else features
        r = df.loc[[idx]].iloc[0]
        stint = df[
            (df["race_id"] == r["race_id"])
            & (df["Driver"] == r["Driver"])
            & (df["Stint"] == r["Stint"])
            & (df["LapNumber"] <= r["LapNumber"])
        ].sort_values("LapNumber").tail(self.seq_len)
        x_flat = self.encoder_.transform(stint[cols])
        n_feats = x_flat.shape[1]
        seq = np.zeros((1, self.seq_len, n_feats + 1), dtype=float)
        k = len(x_flat)
        seq[0, self.seq_len - k :, :n_feats] = x_flat
        seq[0, self.seq_len - k :, n_feats] = 1.0
        return self._forward(seq, cache=False)

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if isinstance(X, pd.DataFrame) and all(c in X.columns for c in (*STINT_KEYS, "LapNumber")):
            return self.predict_df(X)
        x_flat = self.encoder_.transform(X)
        seqs = np.zeros((len(x_flat), self.seq_len, x_flat.shape[1] + 1), dtype=float)
        seqs[:, -1, : x_flat.shape[1]] = x_flat
        seqs[:, -1, x_flat.shape[1]] = 1.0
        return self._forward(seqs, cache=False)
