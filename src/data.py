"""Row-level feature cleaning shared by evaluation and final prediction."""
from __future__ import annotations

import numpy as np
import pandas as pd

WEIGHT_CAP = 47_500.0


def clean_features(df: pd.DataFrame) -> pd.DataFrame:
    """Row-level fixes that do not need other rows (safe to apply to any split)."""
    df = df.copy()
    # Negative weights are sign errors (|w| matches the positive distribution, min 5,000).
    df["weight_was_negative"] = (df["weight"] < 0).astype(int)
    df["weight"] = df["weight"].abs()
    # Normalise categorical text just in case.
    for col in ("pickup", "delivery", "equipment"):
        df[col] = df[col].astype(str).str.strip()
    return df
