"""Helpers for tabular feature column selection."""

from __future__ import annotations

import pandas as pd
from sklearn.impute import SimpleImputer


def median_imputer() -> SimpleImputer:
    return SimpleImputer(strategy="median", keep_empty_features=True)


def filter_observed_columns(frame: pd.DataFrame, cols: list[str]) -> list[str]:
    """Drop columns with no finite variation (all NaN or constant)."""
    observed: list[str] = []
    for name in cols:
        if name not in frame.columns:
            continue
        non_na = frame[name].dropna()
        if non_na.empty or non_na.nunique() <= 1:
            continue
        observed.append(name)
    return observed