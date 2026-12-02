"""Sklearn-compatible NumPy neural trainers (MLP & pure-NumPy Causal 1D-CNN).

Both models use our from-scratch NumPy library with train-only ``TabularPreprocessor``,
AdamW decoupled weight decay, LR scheduling, gradient clipping, and validation
early stopping restoring exact best-epoch weights.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..features import TabularPreprocessor
from ..models import masked_mae
from .activations import make_activation
from .layers import Conv1D, Dense, Dropout, LastTimestep, Layer, LayerNorm, Sequential
from .losses import make_loss
from .optimizers import Adam, CosineAnnealingLR, ReduceLROnPlateau, SGD, StepLR, clip_grad_norm

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class MLPConfig:
    hidden_dims: tuple[int, ...] = (64, 32)
    activation: str = "silu"
    use_layernorm: bool = True
    dropout: float = 0.1
    loss: str = "huber"
    huber_delta: float = 0.75
    optimizer: str = "adam"
    lr: float = 3e-3
    weight_decay: float = 1e-3
    scheduler: str = "cosine"       # "cosine" | "plateau" | "step" | "none"
    batch_size: int = 128
    epochs: int = 80
    patience: int = 12
    grad_clip: float = 5.0
    seed: int = 42


@dataclass(frozen=True)
class NumPyCNNConfig:
    channels: int = 32
    seq_len: int = 6
    kernel_size: int = 3
    activation: str = "silu"
    use_layernorm: bool = True
    dropout: float = 0.1
    loss: str = "huber"
    huber_delta: float = 0.75
    lr: float = 2.5e-3
    weight_decay: float = 1e-3
    scheduler: str = "cosine"
    batch_size: int = 128
    epochs: int = 60
    patience: int = 10
    grad_clip: float = 5.0
    seed: int = 42


def _build_mlp(in_features: int, out_features: int, cfg: MLPConfig) -> Sequential:
    layers: list[Layer] = []
    dim = in_features
    init = "xavier" if cfg.activation in ("tanh", "sigmoid") else "he"
    for i, hidden in enumerate(cfg.hidden_dims):
        layers.append(Dense(dim, hidden, init=init, seed=cfg.seed + i * 17, name=f"fc{i + 1}"))
        if cfg.use_layernorm:
            layers.append(LayerNorm(hidden, name=f"ln{i + 1}"))
        layers.append(make_activation(cfg.activation))
        if cfg.dropout > 0.0:
            layers.append(Dropout(cfg.dropout, seed=cfg.seed + 100 + i))
        dim = hidden
    layers.append(Dense(dim, out_features, init="xavier", seed=cfg.seed + 999, name="head"))
    return Sequential(layers)


def _build_numpy_cnn(in_channels: int, out_features: int, cfg: NumPyCNNConfig) -> Sequential:
    pad = (cfg.kernel_size - 1, 0)  # strictly causal left-only padding
    init = "xavier" if cfg.activation in ("tanh", "sigmoid") else "he"
    layers: list[Layer] = [
        Conv1D(in_channels, cfg.channels, cfg.kernel_size, padding=pad, init=init, seed=cfg.seed, name="conv1"),
    ]
    if cfg.use_layernorm:
        layers.append(LayerNorm(cfg.channels, name="ln1"))
    layers.append(make_activation(cfg.activation))
    if cfg.dropout > 0.0:
        layers.append(Dropout(cfg.dropout, seed=cfg.seed + 11))

    layers.append(
        Conv1D(cfg.channels, cfg.channels, cfg.kernel_size, padding=pad, init=init, seed=cfg.seed + 23, name="conv2")
    )
    if cfg.use_layernorm:
        layers.append(LayerNorm(cfg.channels, name="ln2"))
    layers.append(make_activation(cfg.activation))
    layers.append(LastTimestep())
    layers.append(Dense(cfg.channels, out_features, init="xavier", seed=cfg.seed + 99, name="head"))
    return Sequential(layers)


def _train_sequential(
    net: Sequential,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray | None,
    y_va: np.ndarray | None,
    *,
    loss_name: str,
    huber_delta: float,
    optimizer_name: str,
    lr: float,
    weight_decay: float,
    scheduler_name: str,
    batch_size: int,
    epochs: int,
    patience: int,
    grad_clip: float,
    seed: int,
) -> tuple[dict[str, list[float]], int, float]:
    """Shared mini-batch masked training loop with LR scheduling and early stopping."""
    criterion = make_loss(loss_name, delta=huber_delta)
    params = net.parameters()
    if optimizer_name.lower() == "sgd":
        opt = SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)
    else:
        opt = Adam(params, lr=lr, weight_decay=weight_decay, decoupled_wd=True)

    sched_key = scheduler_name.lower()
    if sched_key == "cosine":
        sched = CosineAnnealingLR(opt, t_max=epochs, eta_min=lr * 0.02)
    elif sched_key == "plateau":
        sched = ReduceLROnPlateau(opt, factor=0.5, patience=max(3, patience // 2))
    elif sched_key == "step":
        sched = StepLR(opt, step_size=max(1, epochs // 3), gamma=0.5)
    else:
        sched = None

    has_val = x_va is not None and y_va is not None and len(x_va) > 0
    rng = np.random.default_rng(seed)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "val_mae": [], "lr": []}
    best_score = float("inf")
    best_state: list[np.ndarray] | None = None
    best_epoch = 0
    stale = 0
    n = len(x_tr)
    bs = min(batch_size, n)

    for epoch in range(1, epochs + 1):
        net.train()
        perm = rng.permutation(n)
        batch_losses: list[float] = []

        for start in range(0, n, bs):
            idx = perm[start : start + bs]
            xb, yb = x_tr[idx], y_tr[idx]
            if not np.isfinite(yb).any():
                continue
            pred = net.forward(xb)
            loss_val = criterion.forward(pred, yb)
            net.backward(criterion.backward(pred, yb))
            clip_grad_norm(params, grad_clip)
            opt.step()
            batch_losses.append(loss_val)

        train_loss = float(np.mean(batch_losses)) if batch_losses else float("nan")
        history["train_loss"].append(train_loss)
        history["lr"].append(float(opt.lr))

        if has_val and x_va is not None and y_va is not None:
            net.eval()
            va_pred = net.forward(x_va)
            va_loss = criterion.forward(va_pred, y_va)
            va_mae = masked_mae(y_va, va_pred)
            history["val_loss"].append(va_loss)
            history["val_mae"].append(va_mae)

            if sched is not None:
                sched.step(va_mae)

            if va_mae < best_score - 1e-5:
                best_score = va_mae
                best_state = net.state_dict()
                best_epoch = epoch
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break
        elif sched is not None:
            sched.step(train_loss)

    if best_state is not None:
        net.load_state_dict(best_state)
    else:
        best_epoch = len(history["train_loss"])
        best_score = float("nan")
    net.eval()
    return history, best_epoch, best_score


class NumPyMLPRegressor:
    """Multi-horizon pace forecaster powered entirely by our from-scratch NumPy NN library.

    Shares the exact same ``TabularPreprocessor`` (fitted on training races only) and
    ``predict(X: DataFrame) -> ndarray[n, horizon]`` contract as Person 1's baselines.
    """

    def __init__(
        self,
        numeric: list[str],
        categorical: list[str],
        horizon: int = 5,
        mlp_cfg: MLPConfig | None = None,
    ) -> None:
        self.numeric = list(numeric)
        self.categorical = list(categorical)
        self.horizon = int(horizon)
        self.cfg = mlp_cfg or MLPConfig()
        self.prep_: TabularPreprocessor | None = None
        self.net_: Sequential | None = None
        self.history_: dict[str, list[float]] = {}
        self.best_epoch_: int = 0
        self.best_val_mae_: float = float("nan")

    def num_parameters(self) -> int:
        return self.net_.num_parameters() if self.net_ is not None else 0

    def fit(
        self,
        X_tr: pd.DataFrame,
        Y_tr: np.ndarray,
        X_va: pd.DataFrame | None = None,
        Y_va: np.ndarray | None = None,
    ) -> "NumPyMLPRegressor":
        Y_tr = np.asarray(Y_tr, dtype=np.float64)
        self.prep_ = TabularPreprocessor(self.numeric, self.categorical, scale=True).fit(X_tr)
        x_tr = self.prep_.transform(X_tr)

        has_any = np.isfinite(Y_tr).any(axis=1)
        x_tr, y_tr = x_tr[has_any], Y_tr[has_any]
        if len(x_tr) == 0:
            raise ValueError("no training rows contain a finite target")

        has_val = X_va is not None and Y_va is not None and len(X_va) > 0
        x_va = self.prep_.transform(X_va) if has_val else None
        y_va = np.asarray(Y_va, dtype=np.float64) if has_val else None

        self.net_ = _build_mlp(x_tr.shape[1], Y_tr.shape[1], self.cfg)
        self.history_, self.best_epoch_, self.best_val_mae_ = _train_sequential(
            self.net_, x_tr, y_tr, x_va, y_va,
            loss_name=self.cfg.loss,
            huber_delta=self.cfg.huber_delta,
            optimizer_name=self.cfg.optimizer,
            lr=self.cfg.lr,
            weight_decay=self.cfg.weight_decay,
            scheduler_name=self.cfg.scheduler,
            batch_size=self.cfg.batch_size,
            epochs=self.cfg.epochs,
            patience=self.cfg.patience,
            grad_clip=self.cfg.grad_clip,
            seed=self.cfg.seed,
        )
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.prep_ is None or self.net_ is None:
            raise RuntimeError("NumPyMLPRegressor must be fitted before calling predict()")
        self.net_.eval()
        return self.net_.forward(self.prep_.transform(X))


class NumPyTemporalCNNRegressor:
    """Zero-dependency pure-NumPy Causal 1D-CNN over rolling stint windows.

    Built exclusively from ``pitwall.nn`` primitives (``Conv1D``, ``LayerNorm``,
    ``LastTimestep``, ``Dense``). Serves both as a pure-NumPy sequence demonstration
    and as an automatic fallback when PyTorch is not installed.
    """

    requires_full_frame: bool = True

    def __init__(
        self,
        numeric: list[str],
        categorical: list[str],
        horizon: int = 5,
        cnn_cfg: NumPyCNNConfig | None = None,
    ) -> None:
        self.numeric = list(numeric)
        self.categorical = list(categorical)
        self.features = [*self.numeric, *self.categorical]
        self.horizon = int(horizon)
        self.cfg = cnn_cfg or NumPyCNNConfig()
        self.prep_: TabularPreprocessor | None = None
        self.net_: Sequential | None = None
        self.history_: dict[str, list[float]] = {}
        self.best_epoch_: int = 0
        self.best_val_mae_: float = float("nan")

    def num_parameters(self) -> int:
        return self.net_.num_parameters() if self.net_ is not None else 0

    def fit(
        self,
        train_df: pd.DataFrame,
        Y_tr: np.ndarray,
        val_df: pd.DataFrame | None = None,
        Y_va: np.ndarray | None = None,
    ) -> "NumPyTemporalCNNRegressor":
        from ..sequence import build_stint_sequences

        Y_tr = np.asarray(Y_tr, dtype=np.float64)
        self.prep_ = TabularPreprocessor(self.numeric, self.categorical, scale=True).fit(train_df[self.features])
        x_tr = build_stint_sequences(
            train_df, self.prep_.transform(train_df[self.features]), self.cfg.seq_len
        ).astype(np.float64)

        has_any = np.isfinite(Y_tr).any(axis=1)
        x_tr, y_tr = x_tr[has_any], Y_tr[has_any]
        if len(x_tr) == 0:
            raise ValueError("no training rows contain a finite target")

        has_val = val_df is not None and Y_va is not None and len(val_df) > 0
        x_va = (
            build_stint_sequences(
                val_df, self.prep_.transform(val_df[self.features]), self.cfg.seq_len
            ).astype(np.float64)
            if has_val
            else None
        )
        y_va = np.asarray(Y_va, dtype=np.float64) if has_val else None

        self.net_ = _build_numpy_cnn(x_tr.shape[2], self.horizon, self.cfg)
        self.history_, self.best_epoch_, self.best_val_mae_ = _train_sequential(
            self.net_, x_tr, y_tr, x_va, y_va,
            loss_name=self.cfg.loss,
            huber_delta=self.cfg.huber_delta,
            optimizer_name="adam",
            lr=self.cfg.lr,
            weight_decay=self.cfg.weight_decay,
            scheduler_name=self.cfg.scheduler,
            batch_size=self.cfg.batch_size,
            epochs=self.cfg.epochs,
            patience=self.cfg.patience,
            grad_clip=self.cfg.grad_clip,
            seed=self.cfg.seed,
        )
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.prep_ is None or self.net_ is None:
            raise RuntimeError("NumPyTemporalCNNRegressor must be fitted before calling predict()")
        from ..sequence import build_stint_sequences

        self.net_.eval()
        x_seq = build_stint_sequences(df, self.prep_.transform(df[self.features]), self.cfg.seq_len).astype(np.float64)
        return self.net_.forward(x_seq)


def numpy_mlp_candidates(
    numeric: list[str],
    categorical: list[str],
    horizon: int = 5,
    seed: int = 42,
    epochs: int = 80,
) -> dict[str, NumPyMLPRegressor]:
    """Compact hyperparameter grid tuning width, regularization, and activation on validation."""
    configs = {
        "mlp(64x32,silu,wd=1e-3)": MLPConfig(
            hidden_dims=(64, 32), activation="silu", dropout=0.10, lr=3e-3,
            weight_decay=1e-3, scheduler="cosine", epochs=epochs, patience=12, seed=seed,
        ),
        "mlp(128x64,silu,wd=2e-3)": MLPConfig(
            hidden_dims=(128, 64), activation="silu", dropout=0.15, lr=2.5e-3,
            weight_decay=2e-3, scheduler="cosine", epochs=epochs, patience=12, seed=seed + 1,
        ),
        "mlp(64x32,relu,plateau)": MLPConfig(
            hidden_dims=(64, 32), activation="relu", dropout=0.10, lr=3e-3,
            weight_decay=1e-3, scheduler="plateau", epochs=epochs, patience=12, seed=seed + 2,
        ),
    }
    return {
        name: NumPyMLPRegressor(numeric, categorical, horizon=horizon, mlp_cfg=cfg)
        for name, cfg in configs.items()
    }


def fit_best_numpy_mlp(
    numeric: list[str],
    categorical: list[str],
    X_tr: pd.DataFrame,
    Y_tr: np.ndarray,
    X_va: pd.DataFrame,
    Y_va: np.ndarray,
    horizon: int = 5,
    seed: int = 42,
    epochs: int = 80,
) -> tuple[str, NumPyMLPRegressor, dict[str, float]]:
    """Train each NumPy MLP configuration on train and select the lowest validation MAE winner."""
    grid = numpy_mlp_candidates(numeric, categorical, horizon=horizon, seed=seed, epochs=epochs)
    scores: dict[str, float] = {}
    for name, model in grid.items():
        model.fit(X_tr, Y_tr, X_va, Y_va)
        scores[name] = masked_mae(Y_va, model.predict(X_va))
        log.info("  %s -> val MAE %.4f (best epoch %d)", name, scores[name], model.best_epoch_)
    best = min(scores, key=lambda k: (np.isnan(scores[k]), scores[k]))
    return best, grid[best], scores
