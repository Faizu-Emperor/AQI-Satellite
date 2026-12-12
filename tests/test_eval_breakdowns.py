from __future__ import annotations

import numpy as np
import pandas as pd

from aqi.eval.breakdowns import season_from_month
from aqi.eval.metrics import category_confusion_df, pearson_r, regression_metrics


def test_season_from_month():
    cfg = {"winter": [12, 1, 2], "summer": [3, 4, 5, 6], "monsoon": [7, 8, 9, 10, 11]}
    assert season_from_month(1, cfg) == "winter"
    assert season_from_month(5, cfg) == "summer"
    assert season_from_month(8, cfg) == "monsoon"


def test_pearson_and_confusion_shape():
    y = np.array([25.0, 45.0, 75.0, 110.0])
    pred = y + np.array([2.0, -2.0, 3.0, -5.0])
    m = regression_metrics(y, pred)
    assert "pearson_r" in m
    assert m["pearson_r"] > 0.9
    cm = category_confusion_df(y, pred)
    assert cm.shape == (6, 6)