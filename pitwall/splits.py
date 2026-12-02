"""Race-level train / val / test splits.

Whole races (or whole circuits) go into exactly one split so no lap of a held-out
race is ever seen during training. Saved as JSON (``splits.json``) so Person 1
and Person 2 evaluate every model on the exact same races.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config


def make_split(
    df: pd.DataFrame,
    cfg: Config,
    by: str = "race_id",
    chronological: bool = False,
) -> dict[str, object]:
    """Split unique values of ``by`` (``"race_id"`` or ``"circuit"``) into train / val / test.

    When ``chronological=True`` (for ``by="race_id"``), the earliest races go to
    ``train``, the next slice to ``val``, and the most recent races to ``test``.
    Otherwise, groups are deterministically shuffled with ``cfg.seed``.
    """
    if by not in df.columns:
        raise ValueError(f"split column {by!r} is not in the dataset")
    groups = sorted(df[by].dropna().unique().tolist())
    if len(groups) < cfg.min_races_for_split:
        raise ValueError(
            f"need at least {cfg.min_races_for_split} distinct {by} values to split, got {len(groups)}. "
            "Load more races/seasons (for example `YEARS = (2024, 2025)`)."
        )

    n_test = max(1, round(len(groups) * cfg.test_frac))
    n_val = max(1, round(len(groups) * cfg.val_frac))
    n_test = min(n_test, len(groups) - 2)
    n_val = min(n_val, len(groups) - n_test - 1)

    if chronological:
        n_train = len(groups) - n_val - n_test
        return {
            "by": by,
            "chronological": True,
            "train": groups[:n_train],
            "val": groups[n_train:n_train + n_val],
            "test": groups[n_train + n_val:],
        }

    rng = np.random.default_rng(cfg.seed)
    rng.shuffle(groups)
    return {
        "by": by,
        "chronological": False,
        "test": sorted(groups[:n_test]),
        "val": sorted(groups[n_test:n_test + n_val]),
        "train": sorted(groups[n_test + n_val:]),
    }


def apply_split(df: pd.DataFrame, split: dict) -> dict[str, pd.DataFrame]:
    """Slice ``df`` into ``{"train", "val", "test"}`` DataFrames matching ``split``."""
    by = split["by"]
    return {name: df[df[by].isin(split[name])].reset_index(drop=True) for name in ("train", "val", "test")}


def save_split(split: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split, indent=2, default=str))


def load_split(path: Path) -> dict:
    return json.loads(path.read_text())
