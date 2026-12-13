import numpy as np
import pandas as pd

from aqi.data.feature_columns import filter_observed_columns, median_imputer
from aqi.data.tabular_preprocess import TabularPreprocessor
from aqi.train.baselines import tabular_feature_columns


def test_median_imputer_keeps_all_nan_feature_column_width():
    frame = pd.DataFrame(
        {
            "t2m": [300.0, 301.0, 302.0],
            "blh": [np.nan, np.nan, np.nan],
            "pm25": [40.0, 50.0, 60.0],
        }
    )
    feature_cols = ["t2m", "blh"]
    train_idx = [0, 1, 2]
    values = frame.iloc[train_idx][feature_cols].to_numpy(dtype=float)
    imputed = median_imputer().fit_transform(values)
    assert imputed.shape == (3, len(feature_cols))

    tab = TabularPreprocessor.fit(frame, train_idx, feature_cols)
    out = tab.transform(frame, train_idx)
    assert out.shape == (3, len(feature_cols))


def test_tabular_feature_columns_drops_unobserved():
    frame = pd.DataFrame(
        {
            "t2m": [300.0, 301.0],
            "blh": [np.nan, np.nan],
            "cloud_fraction": [0.1, 0.1],
            "pm25": [40.0, 50.0],
            "station_id": [1, 2],
        }
    )
    cols = tabular_feature_columns(frame)
    assert "t2m" in cols
    assert "blh" not in cols
    assert "cloud_fraction" not in cols


def test_filter_observed_columns_preserves_varying_series():
    frame = pd.DataFrame({"a": [1.0, 2.0], "b": [np.nan, np.nan]})
    assert filter_observed_columns(frame, ["a", "b"]) == ["a"]