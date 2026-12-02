"""Person 2: Deep Learning sequence extension (Causal Temporal 1D-CNN & GRU).

Instead of seeing only a single lap snapshot, sequence models consume a causal
rolling window of the last ``seq_len`` clean laps in the *same stint* to model
multi-lap tyre degradation dynamics directly.

Both architectures use the exact same ``splits.json`` races, ``TabularPreprocessor``
fitted on training races only, and NaN-masked multi-horizon targets ``y_1..y_5``.
"""
from __future__ import annotations

import copy
import importlib.util
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .clean import STINT_KEYS
from .features import TabularPreprocessor
from .models import masked_mae

log = logging.getLogger(__name__)


def torch_available() -> bool:
    """True when PyTorch can be imported."""
    return importlib.util.find_spec("torch") is not None


def select_device(preferred: str = "auto") -> str:
    """Choose CUDA (Colab GPU), MPS, or CPU gracefully."""
    if not torch_available():
        return "cpu"
    import torch

    if preferred != "auto":
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def build_stint_sequences(
    df: pd.DataFrame,
    X_flat: np.ndarray,
    seq_len: int = 8,
) -> np.ndarray:
    """Build strictly causal ``(N, seq_len, F + 1)`` stint windows aligned 1-to-1 with ``df``.

    Each row ``i`` receives up to the last ``seq_len`` laps in the same
    ``(race_id, Driver, Stint)`` with ``LapNumber <= row.LapNumber``, ordered
    oldest -> newest and left-padded with zeros. Channel ``-1`` is a binary
    validity mask (1.0 = real lap, 0.0 = padding).
    """
    n, f = X_flat.shape
    seq = np.zeros((n, seq_len, f + 1), dtype=np.float32)
    if n == 0:
        return seq

    order_df = pd.DataFrame({
        "race_id": df["race_id"].to_numpy(),
        "Driver": df["Driver"].to_numpy(),
        "Stint": df["Stint"].to_numpy(),
        "LapNumber": df["LapNumber"].to_numpy(),
        "_pos": np.arange(n, dtype=np.int64),
    })
    for _, g in order_df.groupby(STINT_KEYS, sort=False):
        pos = g.sort_values("LapNumber", kind="mergesort")["_pos"].to_numpy()
        m = len(pos)
        block = np.empty((m, f + 1), dtype=np.float32)
        block[:, :f] = X_flat[pos]
        block[:, f] = 1.0
        padded = np.vstack([np.zeros((seq_len - 1, f + 1), dtype=np.float32), block])
        windows = np.lib.stride_tricks.sliding_window_view(padded, seq_len, axis=0)
        seq[pos] = windows.transpose(0, 2, 1)
    return seq


@dataclass(frozen=True)
class SequenceConfig:
    arch: str = "cnn"              # "cnn" (Temporal 1D-CNN) | "gru" (Multi-layer GRU)
    seq_len: int = 8
    hidden_dim: int = 64
    num_layers: int = 2
    dropout: float = 0.15
    lr: float = 2e-3
    weight_decay: float = 1e-3
    huber_delta: float = 0.75
    batch_size: int = 128
    epochs: int = 60
    patience: int = 10
    grad_clip: float = 5.0
    seed: int = 42
    device: str = "auto"


def _make_torch_module(in_features: int, horizon: int, cfg: SequenceConfig):
    """Instantiate either ``TemporalCNNNet`` or ``GRUPaceNet`` lazily using PyTorch."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class _CausalConvBlock(nn.Module):
        def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float) -> None:
            super().__init__()
            self.pad = (kernel_size - 1) * dilation
            self.conv1 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)
            self.conv2 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)
            self.norm1 = nn.LayerNorm(channels)
            self.norm2 = nn.LayerNorm(channels)
            self.drop = nn.Dropout(dropout)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: (B, C, L)
            h = F.pad(x, (self.pad, 0))
            h = self.conv1(h)
            h = self.norm1(h.transpose(1, 2)).transpose(1, 2)
            h = self.drop(F.gelu(h))

            h = F.pad(h, (self.pad, 0))
            h = self.conv2(h)
            h = self.norm2(h.transpose(1, 2)).transpose(1, 2)
            h = self.drop(F.gelu(h))
            return x + h

    class TemporalCNNNet(nn.Module):
        """Causal dilated 1D-CNN over the stint window + current-lap residual skip."""

        def __init__(self) -> None:
            super().__init__()
            c = cfg.hidden_dim
            self.in_proj = nn.Conv1d(in_features, c, kernel_size=1)
            self.blocks = nn.ModuleList([
                _CausalConvBlock(c, kernel_size=3, dilation=2 ** i, dropout=cfg.dropout)
                for i in range(max(1, cfg.num_layers))
            ])
            self.skip = nn.Linear(in_features, c)
            self.head = nn.Sequential(
                nn.LayerNorm(c * 2),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(c * 2, c // 2),
                nn.GELU(),
                nn.Linear(c // 2, horizon),
            )

        def forward(self, seq: torch.Tensor) -> torch.Tensor:
            # seq: (B, L, F+1)
            h = self.in_proj(seq.transpose(1, 2))
            for block in self.blocks:
                h = block(h)
            last_step = h[:, :, -1]
            cur_skip = self.skip(seq[:, -1, :])
            return self.head(torch.cat([last_step, cur_skip], dim=-1))

    class GRUPaceNet(nn.Module):
        """Multi-layer GRU over causal stint history + current-lap residual skip."""

        def __init__(self) -> None:
            super().__init__()
            c = cfg.hidden_dim
            self.in_proj = nn.Sequential(
                nn.Linear(in_features, c),
                nn.LayerNorm(c),
                nn.GELU(),
            )
            gru_drop = cfg.dropout if cfg.num_layers > 1 else 0.0
            self.gru = nn.GRU(
                input_size=c,
                hidden_size=c,
                num_layers=max(1, cfg.num_layers),
                batch_first=True,
                dropout=gru_drop,
            )
            self.skip = nn.Linear(in_features, c)
            self.head = nn.Sequential(
                nn.LayerNorm(c * 2),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(c * 2, c // 2),
                nn.GELU(),
                nn.Linear(c // 2, horizon),
            )

        def forward(self, seq: torch.Tensor) -> torch.Tensor:
            h_in = self.in_proj(seq)
            _, h_n = self.gru(h_in)
            last_hidden = h_n[-1]
            cur_skip = self.skip(seq[:, -1, :])
            return self.head(torch.cat([last_hidden, cur_skip], dim=-1))

    arch = cfg.arch.strip().lower()
    if arch in ("cnn", "1d_cnn", "tcn"):
        return TemporalCNNNet()
    if arch == "gru":
        return GRUPaceNet()
    raise ValueError(f"unknown sequence architecture {cfg.arch!r}; choose 'cnn' or 'gru'")


def _masked_huber_torch(pred, target, delta: float):
    import torch

    valid = torch.isfinite(target)
    if not valid.any():
        return pred.sum() * 0.0
    safe_t = torch.where(valid, target, torch.zeros_like(target))
    diff = torch.abs(pred - safe_t)
    quad = torch.clamp(diff, max=delta)
    lin = diff - quad
    elem = 0.5 * quad ** 2 + delta * lin
    return elem[valid].mean()


class SequencePaceRegressor:
    """PyTorch 1D-CNN / GRU sequence model with unified ``fit`` / ``predict`` interface.

    Note: ``predict(df)`` expects a DataFrame containing ``STINT_KEYS``, ``LapNumber``,
    and the model's feature columns so it can assemble each row's causal stint window.
    """

    requires_full_frame: bool = True

    def __init__(
        self,
        numeric: list[str],
        categorical: list[str],
        horizon: int = 5,
        seq_cfg: SequenceConfig | None = None,
    ) -> None:
        self.numeric = list(numeric)
        self.categorical = list(categorical)
        self.features = [*self.numeric, *self.categorical]
        self.horizon = int(horizon)
        self.cfg = seq_cfg or SequenceConfig()
        self.prep_: TabularPreprocessor | None = None
        self.in_features_: int = 0
        self.state_dict_: dict | None = None
        self.history_: dict[str, list[float]] = {}
        self.best_epoch_: int = 0
        self.best_val_mae_: float = float("nan")
        self.device_used_: str = "cpu"
        self._n_params: int = 0

    def num_parameters(self) -> int:
        return self._n_params

    def fit(
        self,
        train_df: pd.DataFrame,
        Y_tr: np.ndarray,
        val_df: pd.DataFrame | None = None,
        Y_va: np.ndarray | None = None,
    ) -> "SequencePaceRegressor":
        if not torch_available():
            raise ImportError("PyTorch is required for SequencePaceRegressor; run `pip install torch`")
        import torch
        from torch.utils.data import DataLoader, TensorDataset

        torch.manual_seed(self.cfg.seed)
        np.random.seed(self.cfg.seed)
        device = select_device(self.cfg.device)
        self.device_used_ = device

        Y_tr = np.asarray(Y_tr, dtype=np.float32)
        self.prep_ = TabularPreprocessor(self.numeric, self.categorical, scale=True).fit(train_df[self.features])
        x_tr_seq = build_stint_sequences(train_df, self.prep_.transform(train_df[self.features]), self.cfg.seq_len)

        has_any = np.isfinite(Y_tr).any(axis=1)
        x_tr_seq, y_tr = x_tr_seq[has_any], Y_tr[has_any]
        if len(x_tr_seq) == 0:
            raise ValueError("no training rows contain a finite target")

        has_val = val_df is not None and Y_va is not None and len(val_df) > 0
        x_va_seq = (
            build_stint_sequences(val_df, self.prep_.transform(val_df[self.features]), self.cfg.seq_len)
            if has_val
            else None
        )
        y_va_np = np.asarray(Y_va, dtype=np.float32) if has_val else None

        self.in_features_ = int(x_tr_seq.shape[2])
        net = _make_torch_module(self.in_features_, self.horizon, self.cfg).to(device)
        self._n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)

        optimizer = torch.optim.AdamW(
            net.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, self.cfg.epochs), eta_min=self.cfg.lr * 0.02
        )

        ds = TensorDataset(torch.from_numpy(x_tr_seq), torch.from_numpy(y_tr))
        gen = torch.Generator().manual_seed(self.cfg.seed)
        loader = DataLoader(ds, batch_size=min(self.cfg.batch_size, len(ds)), shuffle=True, generator=gen)

        x_va_t = torch.from_numpy(x_va_seq).to(device) if x_va_seq is not None else None
        y_va_t = torch.from_numpy(y_va_np).to(device) if y_va_np is not None else None

        history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "val_mae": [], "lr": []}
        best_score = float("inf")
        best_state = None
        best_epoch = 0
        stale = 0

        for epoch in range(1, self.cfg.epochs + 1):
            net.train()
            losses: list[float] = []
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad(set_to_none=True)
                pred = net(xb)
                loss = _masked_huber_torch(pred, yb, self.cfg.huber_delta)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), self.cfg.grad_clip)
                optimizer.step()
                losses.append(float(loss.detach().cpu().item()))

            train_loss = float(np.mean(losses)) if losses else float("nan")
            history["train_loss"].append(train_loss)
            history["lr"].append(float(optimizer.param_groups[0]["lr"]))
            scheduler.step()

            if has_val and x_va_t is not None and y_va_t is not None and y_va_np is not None:
                net.eval()
                with torch.no_grad():
                    va_pred_t = net(x_va_t)
                    va_loss = float(_masked_huber_torch(va_pred_t, y_va_t, self.cfg.huber_delta).cpu().item())
                    va_pred = va_pred_t.cpu().numpy()
                va_mae = masked_mae(y_va_np, va_pred)
                history["val_loss"].append(va_loss)
                history["val_mae"].append(va_mae)

                if va_mae < best_score - 1e-5:
                    best_score = va_mae
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                    best_epoch = epoch
                    stale = 0
                else:
                    stale += 1
                    if stale >= self.cfg.patience:
                        break

        if best_state is None:
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            best_epoch = len(history["train_loss"])

        # Store CPU state dict so joblib serialization works seamlessly across CPU/GPU machines.
        self.state_dict_ = copy.deepcopy(best_state)
        self.best_epoch_ = best_epoch
        self.best_val_mae_ = best_score
        self.history_ = history
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.prep_ is None or self.state_dict_ is None:
            raise RuntimeError("SequencePaceRegressor must be fitted before calling predict()")
        import torch

        device = select_device(self.cfg.device)
        x_seq = build_stint_sequences(df, self.prep_.transform(df[self.features]), self.cfg.seq_len)
        net = _make_torch_module(self.in_features_, self.horizon, self.cfg).to(device)
        net.load_state_dict(self.state_dict_)
        net.eval()

        preds: list[np.ndarray] = []
        bs = max(256, self.cfg.batch_size)
        with torch.no_grad():
            for start in range(0, len(x_seq), bs):
                xb = torch.from_numpy(x_seq[start : start + bs]).to(device)
                preds.append(net(xb).cpu().numpy())
        if not preds:
            return np.empty((0, self.horizon), dtype=float)
        return np.vstack(preds).astype(np.float64)


def fit_best_sequence_model(
    arch: str,
    numeric: list[str],
    categorical: list[str],
    train_df: pd.DataFrame,
    Y_tr: np.ndarray,
    val_df: pd.DataFrame,
    Y_va: np.ndarray,
    horizon: int = 5,
    seq_len: int = 8,
    seed: int = 42,
    epochs: int = 60,
) -> tuple[str, SequencePaceRegressor, dict[str, float]]:
    """Tune hidden width and dropout for ``arch`` (``'cnn'`` or ``'gru'``) on validation races."""
    grid = {
        f"{arch}(h={h},d={d})": SequencePaceRegressor(
            numeric,
            categorical,
            horizon=horizon,
            seq_cfg=SequenceConfig(
                arch=arch,
                seq_len=seq_len,
                hidden_dim=h,
                num_layers=2,
                dropout=d,
                epochs=epochs,
                patience=10,
                seed=seed + i,
            ),
        )
        for i, (h, d) in enumerate(((48, 0.10), (64, 0.15)))
    }
    scores: dict[str, float] = {}
    for name, model in grid.items():
        model.fit(train_df, Y_tr, val_df, Y_va)
        scores[name] = masked_mae(Y_va, model.predict(val_df))
        log.info(
            "  %s (%s) -> val MAE %.4f (best epoch %d)",
            name,
            model.device_used_,
            scores[name],
            model.best_epoch_,
        )
    best = min(scores, key=lambda k: (np.isnan(scores[k]), scores[k]))
    return best, grid[best], scores
