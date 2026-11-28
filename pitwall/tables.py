"""CSV I/O with the dtypes that must survive a round-trip."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

_STR_COLS = {c: str for c in ("race_id", "circuit", "Driver", "Team", "Compound", "TrackStatus")}


def write_table(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def read_table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=_STR_COLS)
