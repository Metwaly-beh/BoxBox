"""Race-level train / val / test splits.

Whole races go to exactly one split, so no lap of a test race is ever seen in training.
The split is saved as JSON so Person 2's models are scored on exactly the same races.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config


def make_split(df: pd.DataFrame, cfg: Config, by: str = "race_id") -> dict[str, list[str]]:
    """Seeded split of the unique values in column `by` ("race_id", or "circuit" to hold out whole tracks)."""
    groups = sorted(df[by].unique())
    if len(groups) < 3:
        raise ValueError(f"need at least 3 distinct {by} values to split, got {len(groups)}")
    rng = np.random.default_rng(cfg.seed)
    rng.shuffle(groups)
    n_test = max(1, round(len(groups) * cfg.test_frac))
    n_val = max(1, round(len(groups) * cfg.val_frac))
    return {
        "by": by,
        "test": sorted(groups[:n_test]),
        "val": sorted(groups[n_test:n_test + n_val]),
        "train": sorted(groups[n_test + n_val:]),
    }


def apply_split(df: pd.DataFrame, split: dict) -> dict[str, pd.DataFrame]:
    by = split["by"]
    return {name: df[df[by].isin(split[name])].reset_index(drop=True) for name in ("train", "val", "test")}


def save_split(split: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split, indent=2))


def load_split(path: Path) -> dict:
    return json.loads(path.read_text())
