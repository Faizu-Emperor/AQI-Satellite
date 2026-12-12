"""Tuned tabular models for ensembling (XGBoost / LightGBM)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

from aqi.train.baselines import tabular_feature_columns


def _seed(cfg: dict[str, Any]) -> int:
    return int(cfg.get("project", {}).get("default_seed", 42))


def xgboost_params(cfg: dict[str, Any]) -> dict[str, Any]:
    params = {
        "n_estimators": 300,
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "objective": "reg:squarederror",
        "random_state": _seed(cfg),
        "n_jobs": -1,
    }
    params.update(cfg.get("xgboost") or {})
    return params


def lightgbm_params(cfg: dict[str, Any]) -> dict[str, Any]:
    params = {
        "n_estimators": 300,
        "max_depth": -1,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": _seed(cfg),
        "n_jobs": -1,
        "verbose": -1,
    }
    params.update(cfg.get("lightgbm") or {})
    return params


def fit_predict_tabular(
    frame: pd.DataFrame,
    feature_cols: list[str],
    train_idx: list[int],
    predict_idx: list[int],
    cfg: dict[str, Any],
    model_type: str,
) -> np.ndarray:
    imputer = SimpleImputer(strategy="median")
    X_train = imputer.fit_transform(frame.iloc[train_idx][feature_cols].to_numpy(dtype=float))
    y_train = frame.iloc[train_idx]["pm25"].to_numpy(dtype=float)
    X_pred = imputer.transform(frame.iloc[predict_idx][feature_cols].to_numpy(dtype=float))

    if model_type == "xgboost":
        import xgboost as xgb

        model = xgb.XGBRegressor(**xgboost_params(cfg))
    elif model_type == "lightgbm":
        import lightgbm as lgb

        model = lgb.LGBMRegressor(**lightgbm_params(cfg))
    else:
        raise ValueError(model_type)

    model.fit(X_train, y_train)
    return np.asarray(model.predict(X_pred), dtype=float)


def tabular_feature_cols_for_cfg(frame: pd.DataFrame) -> list[str]:
    return tabular_feature_columns(frame)