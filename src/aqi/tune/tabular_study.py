"""Optuna tuning for XGBoost / LightGBM with GroupKFold."""

from __future__ import annotations

from typing import Any

import numpy as np
import optuna
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold

from aqi.data.splits import load_dataset_indexed
from aqi.eval.metrics import regression_metrics
from aqi.train.baselines import tabular_feature_columns
from aqi.tune.storage import sqlite_url


def _fit_predict_fold(
    frame: pd.DataFrame,
    feature_cols: list[str],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    params: dict[str, Any],
    model_type: str,
    seed: int,
) -> float:
    imputer = SimpleImputer(strategy="median")
    X_train = imputer.fit_transform(frame.iloc[train_idx][feature_cols].to_numpy(dtype=float))
    y_train = frame.iloc[train_idx]["pm25"].to_numpy(dtype=float)
    X_val = imputer.transform(frame.iloc[val_idx][feature_cols].to_numpy(dtype=float))
    y_val = frame.iloc[val_idx]["pm25"].to_numpy(dtype=float)

    if model_type == "xgboost":
        import xgboost as xgb

        model = xgb.XGBRegressor(**params)
    else:
        import lightgbm as lgb

        model = lgb.LGBMRegressor(**params, verbose=-1)

    model.fit(X_train, y_train)
    pred = model.predict(X_val)
    return regression_metrics(y_val, pred)["rmse"]


def run_tabular_study(
    cfg: dict[str, Any],
    *,
    model_type: str,
    smoke_test: bool,
    resume: bool,
) -> optuna.Study:
    optuna_cfg = cfg.get("optuna", {})
    n_trials = 3 if smoke_test else int(
        optuna_cfg.get("xgb_n_trials" if model_type == "xgboost" else "lgb_n_trials", 80)
    )
    n_folds = 2 if smoke_test else int(optuna_cfg.get("groupkfold_splits", 5))
    seed = int(cfg.get("project", {}).get("default_seed", 42))

    frame = load_dataset_indexed(cfg)
    feature_cols = tabular_feature_columns(frame)
    groups = frame["station_id"].to_numpy()

    storage = sqlite_url(cfg, f"tabular_{model_type}.db")
    study_name = optuna_cfg.get(f"{model_type}_study_name", f"tabular_{model_type}")

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 800, step=100),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
            "random_state": seed,
            "n_jobs": -1,
        }
        if model_type == "xgboost":
            params["objective"] = "reg:squarederror"
        gkf = GroupKFold(n_splits=n_folds)
        scores: list[float] = []
        for train_idx, val_idx in gkf.split(frame, groups=groups):
            scores.append(
                _fit_predict_fold(frame, feature_cols, train_idx, val_idx, params, model_type, seed)
            )
        return float(np.mean(scores))

    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        load_if_exists=resume,
        direction="minimize",
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=not smoke_test)
    return study