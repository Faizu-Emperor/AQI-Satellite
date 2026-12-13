"""Tabular baseline models (Stage 6)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer

from aqi.data.feature_columns import filter_observed_columns, median_imputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from aqi.data.splits import load_dataset_indexed
from aqi.eval.metrics import regression_metrics

EXCLUDE_COLS = {
    "station_id",
    "date",
    "patch_path",
    "pm25",
    "no2",
    "pm25_missing",
    "no2_missing",
    "lat",
    "lon",
    "n_hours",
    "status",
    "error",
    "updated_at",
    "blh_source",
}


def tabular_feature_columns(frame: pd.DataFrame) -> list[str]:
    cols = []
    for name in frame.columns:
        if name in EXCLUDE_COLS:
            continue
        if frame[name].dtype.kind in "iufb":
            cols.append(name)
    return sorted(filter_observed_columns(frame, cols))


def _preprocess_fit_transform(
    X_train: np.ndarray,
    X_other: list[np.ndarray],
    *,
    scale: bool,
) -> tuple[list[np.ndarray], SimpleImputer, StandardScaler | None]:
    imputer = median_imputer()
    X_train_imp = imputer.fit_transform(X_train)
    scaler: StandardScaler | None = None
    if scale:
        scaler = StandardScaler()
        X_train_out = scaler.fit_transform(X_train_imp)
    else:
        X_train_out = X_train_imp
    outputs = [X_train_out]
    for X in X_other:
        X_imp = imputer.transform(X)
        outputs.append(scaler.transform(X_imp) if scaler else X_imp)
    return outputs, imputer, scaler


def get_model_factories(cfg: dict[str, Any]) -> dict[str, Callable[[], Any]]:
    seed = int(cfg.get("project", {}).get("default_seed", 42))
    return {
        "ridge": lambda: Ridge(alpha=1.0, random_state=seed),
        "random_forest": lambda: RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=3,
            random_state=seed,
            n_jobs=-1,
        ),
        "xgboost": lambda: _xgb_regressor(seed),
        "lightgbm": lambda: _lgbm_regressor(seed),
    }


def _xgb_regressor(seed: int):
    import xgboost as xgb

    return xgb.XGBRegressor(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=seed,
        n_jobs=-1,
    )


def _lgbm_regressor(seed: int):
    import lightgbm as lgb

    return lgb.LGBMRegressor(
        n_estimators=300,
        max_depth=-1,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )


def train_eval_split(
    frame: pd.DataFrame,
    feature_cols: list[str],
    train_idx: list[int],
    test_idx: list[int],
    model_name: str,
    model_factory: Callable[[], Any],
    *,
    scale: bool,
) -> dict[str, Any]:
    target = "pm25"
    X_train = frame.iloc[train_idx][feature_cols].to_numpy(dtype=float)
    y_train = frame.iloc[train_idx][target].to_numpy(dtype=float)
    X_test = frame.iloc[test_idx][feature_cols].to_numpy(dtype=float)
    y_test = frame.iloc[test_idx][target].to_numpy(dtype=float)

    if model_name == "ridge":
        pipe = Pipeline(
            [
                ("imputer", median_imputer()),
                ("scaler", StandardScaler()),
                ("model", model_factory()),
            ]
        )
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
    else:
        arrays, _, _ = _preprocess_fit_transform(X_train, [X_test], scale=scale)
        X_train_p, X_test_p = arrays
        model = model_factory()
        model.fit(X_train_p, y_train)
        y_pred = model.predict(X_test_p)

    metrics = regression_metrics(y_test, y_pred)
    return {
        "n_train": len(train_idx),
        "n_test": len(test_idx),
        **metrics,
    }


def load_protocol_splits(splits_dir: Path) -> Iterator[dict[str, Any]]:
    for path in sorted(splits_dir.glob("strict_fold_*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        yield payload
    for name in ("temporal_holdout.json", "random_reference.json"):
        path = splits_dir / name
        if path.is_file():
            yield json.loads(path.read_text(encoding="utf-8"))


@dataclass
class BaselineRunResult:
    rows: pd.DataFrame


def run_baselines(cfg: dict[str, Any], *, smoke_test: bool = False) -> BaselineRunResult:
    frame = load_dataset_indexed(cfg)
    feature_cols = tabular_feature_columns(frame)
    splits_dir = Path(cfg["paths"]["splits_dir"])
    model_names = list(cfg.get("baselines", {}).get("models", ["ridge", "random_forest", "xgboost", "lightgbm"]))
    factories = get_model_factories(cfg)

    results: list[dict[str, Any]] = []
    protocols = list(load_protocol_splits(splits_dir))
    if smoke_test:
        protocols = protocols[:1]

    for split in protocols:
        protocol = split.get("protocol", "unknown")
        fold = split.get("fold")
        reference_only = bool(split.get("reference_only", False))
        train_idx = split["train_idx"]
        test_idx = split["test_idx"]
        if smoke_test and len(train_idx) > 200:
            train_idx = train_idx[:200]
            test_idx = test_idx[: min(80, len(test_idx))]

        for model_name in model_names:
            if model_name not in factories:
                continue
            scale = model_name == "ridge"
            metrics = train_eval_split(
                frame,
                feature_cols,
                train_idx,
                test_idx,
                model_name,
                factories[model_name],
                scale=scale,
            )
            results.append(
                {
                    "protocol": protocol,
                    "fold": fold if fold is not None else -1,
                    "reference_only": reference_only,
                    "model": model_name,
                    **metrics,
                }
            )

    return BaselineRunResult(rows=pd.DataFrame(results))