"""Stage 11: seed-averaged fusion + tabular blend on strict splits."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from aqi.data.splits import load_dataset_indexed, load_split_payload
from aqi.ensemble.blend import MODEL_ORDER, apply_blend_weights, learn_blend_weights
from aqi.ensemble.fusion_predict import predict_fusion_seed_mean
from aqi.ensemble.tabular_models import fit_predict_tabular, tabular_feature_cols_for_cfg
from aqi.eval.metrics import regression_metrics
from aqi.train.fusion import train_fusion_job
from aqi.train.run_logger import init_run_dir, make_run_id


def _ensemble_seeds(cfg: dict[str, Any]) -> list[int]:
    ens = cfg.get("ensemble", {})
    n = int(ens.get("n_seeds", 3))
    seeds = list(cfg.get("fusion", {}).get("seeds", cfg.get("project", {}).get("ensemble_seeds", [42, 7, 123])))
    return [int(s) for s in seeds[:n]]


def _strict_folds(cfg: dict[str, Any], smoke_test: bool) -> list[int]:
    if smoke_test:
        return [0]
    folds = cfg.get("ensemble", {}).get("strict_folds")
    if folds is None:
        folds = cfg.get("fusion", {}).get("strict_folds", [0, 1, 2, 3, 4])
    return [int(f) for f in folds]


def _maybe_train_fusion(
    cfg: dict[str, Any],
    *,
    fold: int,
    seed: int,
    smoke_test: bool,
    train_missing: bool,
    run_dir: Path,
) -> None:
    from aqi.train.fusion import fusion_checkpoint_dir

    ckpt = fusion_checkpoint_dir(cfg, "leave_station_out", fold, seed) / "best.pt"
    if ckpt.is_file():
        return
    if not train_missing:
        raise FileNotFoundError(
            f"Missing fusion checkpoint {ckpt}. Re-run Stage 8 with configs/best.yaml "
            f"or pass --train-missing-fusion."
        )
    train_fusion_job(
        cfg,
        protocol="leave_station_out",
        fold=fold,
        seed=seed,
        smoke_test=smoke_test,
        resume=True,
        run_dir=run_dir,
    )


@dataclass
class EnsembleResult:
    metrics: pd.DataFrame
    weights: dict[str, float]
    best_single_model: str
    best_single_rmse: float
    blend_rmse: float
    blend_beats_best_single: bool
    oof_metrics: dict[str, float]


def run_ensemble(
    cfg: dict[str, Any],
    *,
    smoke_test: bool = False,
    train_missing_fusion: bool = False,
) -> EnsembleResult:
    frame = load_dataset_indexed(cfg)
    feature_cols = tabular_feature_cols_for_cfg(frame)
    splits_dir = Path(cfg["paths"]["splits_dir"])
    seeds = _ensemble_seeds(cfg)
    folds = _strict_folds(cfg, smoke_test)
    grid_step = float(cfg.get("ensemble", {}).get("blend_grid_step", 0.05))
    blend_tabular = bool(cfg.get("ensemble", {}).get("blend_with_xgb", True))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = init_run_dir(cfg, make_run_id("ensemble_smoke" if smoke_test else "ensemble"))

    oof_y: list[float] = []
    oof_fusion: list[float] = []
    oof_xgb: list[float] = []
    oof_lgb: list[float] = []

    test_y: list[float] = []
    test_fusion: list[float] = []
    test_xgb: list[float] = []
    test_lgb: list[float] = []

    per_fold_rows: list[dict[str, Any]] = []
    fold_test_blocks: list[dict[str, Any]] = []

    for fold in folds:
        split = load_split_payload(splits_dir, "leave_station_out", fold)
        train_idx = list(split["train_idx"])
        val_idx = list(split["val_idx"])
        test_idx = list(split["test_idx"])
        if smoke_test:
            train_idx = train_idx[: min(64, len(train_idx))]
            val_idx = val_idx[: min(24, len(val_idx))]
            test_idx = test_idx[: min(24, len(test_idx))]

        for seed in seeds:
            _maybe_train_fusion(
                cfg,
                fold=fold,
                seed=seed,
                smoke_test=smoke_test,
                train_missing=train_missing_fusion,
                run_dir=run_dir,
            )

        y_val = frame.iloc[val_idx]["pm25"].to_numpy(dtype=float)
        pred_fusion_val = predict_fusion_seed_mean(
            cfg,
            frame,
            train_idx=train_idx,
            predict_idx=val_idx,
            fold=fold,
            seeds=seeds,
            device=device,
        )
        oof_y.extend(y_val.tolist())
        oof_fusion.extend(pred_fusion_val.tolist())

        if blend_tabular:
            pred_xgb_val = fit_predict_tabular(frame, feature_cols, train_idx, val_idx, cfg, "xgboost")
            pred_lgb_val = fit_predict_tabular(frame, feature_cols, train_idx, val_idx, cfg, "lightgbm")
            oof_xgb.extend(pred_xgb_val.tolist())
            oof_lgb.extend(pred_lgb_val.tolist())

        y_test = frame.iloc[test_idx]["pm25"].to_numpy(dtype=float)
        pred_fusion_test = predict_fusion_seed_mean(
            cfg,
            frame,
            train_idx=train_idx,
            predict_idx=test_idx,
            fold=fold,
            seeds=seeds,
            device=device,
        )
        test_y.extend(y_test.tolist())
        test_fusion.extend(pred_fusion_test.tolist())

        fold_preds_test: dict[str, np.ndarray] = {"fusion_mean": pred_fusion_test}
        if blend_tabular:
            pred_xgb_test = fit_predict_tabular(frame, feature_cols, train_idx, test_idx, cfg, "xgboost")
            pred_lgb_test = fit_predict_tabular(frame, feature_cols, train_idx, test_idx, cfg, "lightgbm")
            test_xgb.extend(pred_xgb_test.tolist())
            test_lgb.extend(pred_lgb_test.tolist())
            fold_preds_test["xgboost"] = pred_xgb_test
            fold_preds_test["lightgbm"] = pred_lgb_test

        for model_name, pred in fold_preds_test.items():
            m = regression_metrics(y_test, pred)
            per_fold_rows.append(
                {
                    "protocol": "leave_station_out",
                    "split": "test",
                    "fold": fold,
                    "model": model_name,
                    "n_samples": len(test_idx),
                    **m,
                }
            )
        fold_test_blocks.append(
            {
                "fold": fold,
                "y_test": y_test,
                "preds": fold_preds_test,
                "n_samples": len(test_idx),
            }
        )

    y_oof = np.asarray(oof_y, dtype=float)
    mats_oof = [np.asarray(oof_fusion, dtype=float)]
    mats_test = [np.asarray(test_fusion, dtype=float)]
    if blend_tabular:
        mats_oof.append(np.asarray(oof_xgb, dtype=float))
        mats_oof.append(np.asarray(oof_lgb, dtype=float))
        mats_test.append(np.asarray(test_xgb, dtype=float))
        mats_test.append(np.asarray(test_lgb, dtype=float))

    pred_matrix_oof = np.column_stack(mats_oof)
    weights = learn_blend_weights(y_oof, pred_matrix_oof, grid_step=grid_step)

    pred_matrix_test = np.column_stack(mats_test)
    blend_test = apply_blend_weights(pred_matrix_test, weights)
    y_test_all = np.asarray(test_y, dtype=float)

    oof_metrics: dict[str, float] = {}
    for i, name in enumerate(MODEL_ORDER[: pred_matrix_oof.shape[1]]):
        oof_metrics[name] = regression_metrics(y_oof, pred_matrix_oof[:, i])["rmse"]
    oof_metrics["blend"] = regression_metrics(y_oof, apply_blend_weights(pred_matrix_oof, weights))["rmse"]

    blend_metrics = regression_metrics(y_test_all, blend_test)

    for block in fold_test_blocks:
        names = MODEL_ORDER[: len(block["preds"])]
        matrix = np.column_stack([block["preds"][n] for n in names])
        pred_blend_fold = apply_blend_weights(matrix, weights)
        m_fold = regression_metrics(block["y_test"], pred_blend_fold)
        per_fold_rows.append(
            {
                "protocol": "leave_station_out",
                "split": "test",
                "fold": block["fold"],
                "model": "blend",
                "n_samples": block["n_samples"],
                **m_fold,
            }
        )

    per_fold_rows.append(
        {
            "protocol": "leave_station_out",
            "split": "test",
            "fold": -1,
            "model": "blend",
            "n_samples": int(len(y_test_all)),
            **blend_metrics,
        }
    )

    pooled_singles: dict[str, float] = {}
    for i, name in enumerate(MODEL_ORDER[: pred_matrix_test.shape[1]]):
        pooled = regression_metrics(y_test_all, pred_matrix_test[:, i])
        pooled_singles[name] = pooled["rmse"]
        per_fold_rows.append(
            {
                "protocol": "leave_station_out",
                "split": "test",
                "fold": -1,
                "model": name,
                "n_samples": int(len(y_test_all)),
                **pooled,
            }
        )

    best_single_model = min(pooled_singles, key=pooled_singles.get)
    best_single_rmse = pooled_singles[best_single_model]
    blend_rmse = blend_metrics["rmse"]
    beats = blend_rmse < best_single_rmse - 1e-6

    metrics_df = pd.DataFrame(per_fold_rows)
    return EnsembleResult(
        metrics=metrics_df,
        weights=weights,
        best_single_model=best_single_model,
        best_single_rmse=best_single_rmse,
        blend_rmse=blend_rmse,
        blend_beats_best_single=beats,
        oof_metrics=oof_metrics,
    )


def save_ensemble_outputs(cfg: dict[str, Any], result: EnsembleResult) -> tuple[Path, Path]:
    metrics_dir = Path(cfg["paths"]["metrics_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    csv_path = metrics_dir / "ensemble.csv"
    weights_path = metrics_dir / "ensemble_weights.json"
    result.metrics.to_csv(csv_path, index=False)
    payload = {
        "weights": result.weights,
        "oof_rmse": result.oof_metrics,
        "strict_test_pooled": {
            "best_single_model": result.best_single_model,
            "best_single_rmse": result.best_single_rmse,
            "blend_rmse": result.blend_rmse,
            "blend_beats_best_single": result.blend_beats_best_single,
        },
    }
    weights_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return csv_path, weights_path