"""Collect strict-split test predictions for Stage 12 reporting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from aqi.data.splits import load_dataset_indexed, load_split_payload
from aqi.ensemble.blend import MODEL_ORDER, apply_blend_weights, learn_blend_weights
from aqi.ensemble.fusion_predict import predict_fusion_seed_mean, predict_fusion_seeds_stack
from aqi.ensemble.pipeline import _ensemble_seeds, _strict_folds
from aqi.ensemble.tabular_models import fit_predict_tabular, tabular_feature_cols_for_cfg
from aqi.eval.metrics import categories_for_values


def load_blend_weights(cfg: dict[str, Any]) -> dict[str, float] | None:
    path = Path(cfg["paths"]["metrics_dir"]) / "ensemble_weights.json"
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    return dict(payload.get("weights") or {})


def collect_strict_test_predictions(
    cfg: dict[str, Any],
    *,
    smoke_test: bool = False,
) -> tuple[pd.DataFrame, dict[str, float]]:
    frame = load_dataset_indexed(cfg)
    feature_cols = tabular_feature_cols_for_cfg(frame)
    splits_dir = Path(cfg["paths"]["splits_dir"])
    seeds = _ensemble_seeds(cfg)
    folds = _strict_folds(cfg, smoke_test)
    grid_step = float(cfg.get("ensemble", {}).get("blend_grid_step", 0.05))
    blend_tabular = bool(cfg.get("ensemble", {}).get("blend_with_xgb", True))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    weights = load_blend_weights(cfg)
    need_oof = weights is None

    oof_y: list[float] = []
    oof_mats: list[list[float]] = [[], [], []] if blend_tabular else [[]]

    rows: list[dict[str, Any]] = []

    for fold in folds:
        split = load_split_payload(splits_dir, "leave_station_out", fold)
        train_idx = list(split["train_idx"])
        val_idx = list(split["val_idx"])
        test_idx = list(split["test_idx"])
        if smoke_test:
            train_idx = train_idx[: min(64, len(train_idx))]
            val_idx = val_idx[: min(24, len(val_idx))]
            test_idx = test_idx[: min(24, len(test_idx))]

        if need_oof:
            y_val = frame.iloc[val_idx]["pm25"].to_numpy(dtype=float)
            fusion_val = predict_fusion_seed_mean(
                cfg, frame, train_idx=train_idx, predict_idx=val_idx, fold=fold, seeds=seeds, device=device
            )
            oof_y.extend(y_val.tolist())
            oof_mats[0].extend(fusion_val.tolist())
            if blend_tabular:
                xgb_val = fit_predict_tabular(frame, feature_cols, train_idx, val_idx, cfg, "xgboost")
                lgb_val = fit_predict_tabular(frame, feature_cols, train_idx, val_idx, cfg, "lightgbm")
                oof_mats[1].extend(xgb_val.tolist())
                oof_mats[2].extend(lgb_val.tolist())

        seed_stack = predict_fusion_seeds_stack(
            cfg, frame, train_idx=train_idx, predict_idx=test_idx, fold=fold, seeds=seeds, device=device
        )
        pred_fusion = seed_stack.mean(axis=1)
        pred_fusion_std = seed_stack.std(axis=1)

        preds: dict[str, np.ndarray] = {"fusion_mean": pred_fusion}
        if blend_tabular:
            preds["xgboost"] = fit_predict_tabular(frame, feature_cols, train_idx, test_idx, cfg, "xgboost")
            preds["lightgbm"] = fit_predict_tabular(frame, feature_cols, train_idx, test_idx, cfg, "lightgbm")

        sub = frame.iloc[test_idx].copy()
        for name, arr in preds.items():
            sub[f"pred_{name}"] = arr
        sub["fusion_seed_std"] = pred_fusion_std
        sub["fold"] = fold
        sub["pm25_true"] = sub["pm25"].astype(float)

        rows.append(sub)

    pred_frame = pd.concat(rows, ignore_index=True)

    if weights is None:
        y_oof = np.asarray(oof_y, dtype=float)
        mats = [np.asarray(m, dtype=float) for m in oof_mats[: (3 if blend_tabular else 1)]]
        weights = learn_blend_weights(y_oof, np.column_stack(mats), grid_step=grid_step)

    names = MODEL_ORDER[: (3 if blend_tabular else 1)]
    matrix = np.column_stack([pred_frame[f"pred_{n}"].to_numpy(dtype=float) for n in names])
    pred_frame["pred_blend"] = apply_blend_weights(matrix, weights)
    pred_frame["true_category"] = categories_for_values(pred_frame["pm25_true"].to_numpy())
    pred_frame["pred_category"] = categories_for_values(pred_frame["pred_blend"].to_numpy())

    if bool(cfg.get("evaluation", {}).get("uncertainty_from_seed_spread", True)):
        pred_frame["uncertainty_pm25"] = pred_frame["fusion_seed_std"]
    else:
        pred_frame["uncertainty_pm25"] = np.nan

    return pred_frame, weights