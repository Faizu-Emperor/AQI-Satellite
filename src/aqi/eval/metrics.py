"""Regression and CPCB category metrics."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, mean_absolute_error, mean_squared_error, r2_score

from aqi.aqi_utils import AqiCategory, pm25_to_category

CATEGORY_ORDER: list[str] = [c.value for c in AqiCategory]


def _safe_category(pm25: float) -> str:
    if pm25 is None or (isinstance(pm25, float) and (math.isnan(pm25) or math.isinf(pm25))):
        return pm25_to_category(0.0)
    return pm25_to_category(max(0.0, float(pm25)))


def category_index(label: str) -> int:
    return CATEGORY_ORDER.index(label)


def category_accuracy(y_true: Iterable[float], y_pred: Iterable[float]) -> float:
    true_c = [_safe_category(v) for v in y_true]
    pred_c = [_safe_category(v) for v in y_pred]
    if not true_c:
        return float("nan")
    return float(np.mean([t == p for t, p in zip(true_c, pred_c)]))


def within_one_category_accuracy(y_true: Iterable[float], y_pred: Iterable[float]) -> float:
    true_c = [category_index(_safe_category(v)) for v in y_true]
    pred_c = [category_index(_safe_category(v)) for v in y_pred]
    if not true_c:
        return float("nan")
    return float(np.mean([abs(t - p) <= 1 for t, p in zip(true_c, pred_c)]))


def pearson_r(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if mask.sum() < 2:
        return float("nan")
    r = float(np.corrcoef(y_true[mask], y_pred[mask])[0, 1])
    return r


def categories_for_values(values: Iterable[float]) -> list[str]:
    return [_safe_category(v) for v in values]


def category_confusion_df(y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    true_c = categories_for_values(y_true)
    pred_c = categories_for_values(y_pred)
    labels = list(CATEGORY_ORDER)
    cm = confusion_matrix(true_c, pred_c, labels=labels)
    return pd.DataFrame(cm, index=labels, columns=labels)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if mask.sum() == 0:
        nan = float("nan")
        return {
            "rmse": nan,
            "mae": nan,
            "r2": nan,
            "pearson_r": nan,
            "category_accuracy": nan,
            "within_1_category_accuracy": nan,
        }
    yt, yp = y_true[mask], y_pred[mask]
    return {
        "rmse": float(math.sqrt(mean_squared_error(yt, yp))),
        "mae": float(mean_absolute_error(yt, yp)),
        "r2": float(r2_score(yt, yp)),
        "pearson_r": pearson_r(yt, yp),
        "category_accuracy": category_accuracy(yt, yp),
        "within_1_category_accuracy": within_one_category_accuracy(yt, yp),
    }


def metrics_by_group(
    frame: pd.DataFrame,
    group_col: str,
    *,
    y_col: str = "pm25",
    pred_col: str = "pred_blend",
    min_count: int = 5,
) -> pd.DataFrame:
    rows: list[dict[str, float | str | int]] = []
    for key, grp in frame.groupby(group_col, dropna=False):
        if len(grp) < min_count:
            continue
        m = regression_metrics(grp[y_col].to_numpy(), grp[pred_col].to_numpy())
        rows.append({group_col: key, "n": len(grp), **m})
    return pd.DataFrame(rows)