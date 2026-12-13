"""Train-only tabular imputation and scaling for neural models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from aqi.data.feature_columns import median_imputer


@dataclass
class TabularPreprocessor:
    feature_cols: list[str]
    imputer: SimpleImputer
    scaler: StandardScaler

    @classmethod
    def fit(cls, frame, indices: list[int], feature_cols: list[str]) -> TabularPreprocessor:
        values = frame.iloc[indices][feature_cols].to_numpy(dtype=float)
        imputer = median_imputer()
        imputed = imputer.fit_transform(values)
        scaler = StandardScaler()
        scaler.fit(imputed)
        return cls(feature_cols=feature_cols, imputer=imputer, scaler=scaler)

    def transform(self, frame, indices: list[int]) -> np.ndarray:
        values = frame.iloc[indices][self.feature_cols].to_numpy(dtype=float)
        return self.scaler.transform(self.imputer.transform(values)).astype(np.float32)

    def state_dict(self) -> dict:
        return {
            "feature_cols": self.feature_cols,
            "imputer_statistics": self.imputer.statistics_.tolist(),
            "scaler_mean": self.scaler.mean_.tolist(),
            "scaler_scale": self.scaler.scale_.tolist(),
        }

    @classmethod
    def from_state_dict(cls, data: dict) -> TabularPreprocessor:
        stats = np.asarray(data["imputer_statistics"], dtype=float)
        imputer = median_imputer()
        imputer.statistics_ = stats
        imputer._fit_cols = len(stats)
        imputer.n_features_in_ = len(stats)
        scaler = StandardScaler()
        scaler.mean_ = np.asarray(data["scaler_mean"], dtype=float)
        scaler.scale_ = np.asarray(data["scaler_scale"], dtype=float)
        scaler.n_features_in_ = len(scaler.mean_)
        return cls(feature_cols=list(data["feature_cols"]), imputer=imputer, scaler=scaler)

    def transform_row(self, values: np.ndarray) -> np.ndarray:
        row = np.asarray(values, dtype=float).reshape(1, -1)
        return self.scaler.transform(self.imputer.transform(row)).astype(np.float32).reshape(-1)