"""CSV I/O and shared dtype utilities that must survive disk round-trips."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

_STR_COLS = {c: str for c in ("race_id", "circuit", "Driver", "Team", "Compound", "TrackStatus")}
_TRUE_STRINGS = frozenset({"true", "1", "1.0", "yes", "t"})
_FALSE_STRINGS = frozenset({"false", "0", "0.0", "no", "f"})


def write_table(df: pd.DataFrame, path: Path) -> None:
    """Write a DataFrame, creating parent folders; ``.gz`` paths are compressed by pandas."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def read_table(path: Path) -> pd.DataFrame:
    """Read a table written by :func:`write_table`, keeping identifier columns as strings."""
    return pd.read_csv(path, dtype=_STR_COLS, low_memory=False)


def parse_bool_series(values: pd.Series, default: bool | None) -> pd.Series:
    """Parse bool, numeric, or True/False string columns cleanly across pandas/CSV dtypes.

    When ``default`` is ``None``, missing/unparseable entries remain ``NaN`` (float64: 0.0/1.0/NaN).
    When ``default`` is a bool, returns a plain ``bool`` Series with missing values filled.
    """
    if pd.api.types.is_bool_dtype(values):
        if default is None:
            return values.astype(float).where(values.notna(), np.nan)
        return values.fillna(default).astype(bool)

    if pd.api.types.is_numeric_dtype(values):
        positive = values > 0
        if default is None:
            return positive.astype(float).where(values.notna(), np.nan)
        return positive.where(values.notna(), default).astype(bool)

    # Mixed/object/string columns (e.g. FastF1 nullable flags or CSV round-trips).
    out = np.full(len(values), np.nan, dtype=float)
    raw = values.to_numpy()
    for i, v in enumerate(raw):
        if pd.isna(v):
            continue
        if isinstance(v, (bool, np.bool_)):
            out[i] = 1.0 if v else 0.0
        elif isinstance(v, (int, float, np.number)):
            out[i] = 1.0 if float(v) > 0.0 else 0.0
        else:
            txt = str(v).strip().lower()
            if txt in _TRUE_STRINGS:
                out[i] = 1.0
            elif txt in _FALSE_STRINGS:
                out[i] = 0.0

    series = pd.Series(out, index=values.index, dtype=float)
    if default is None:
        return series
    return series.fillna(1.0 if default else 0.0).astype(bool)
