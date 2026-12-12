"""Build fusion + tabular export bundle and regression check vectors."""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from aqi.aqi_utils import breakpoints_from_config
from aqi.data.dataset import compute_band_statistics
from aqi.data.patches import load_patch_npy
from aqi.data.splits import load_dataset_indexed, load_split_payload
from aqi.data.tabular_preprocess import TabularPreprocessor
from aqi.ensemble.blend import MODEL_ORDER, apply_blend_weights
from aqi.ensemble.tabular_models import lightgbm_params, tabular_feature_cols_for_cfg, xgboost_params
from aqi.eval.strict_predictions import load_blend_weights
from aqi.models.fusion import FusionModel
from aqi.models.image_branch import infer_in_channels, resolve_backbone_name
from aqi.train.fusion import fusion_checkpoint_dir
from aqi.train.image_only import load_checkpoint
from aqi.train.run_logger import git_hash


@dataclass
class ExportPaths:
    models_dir: Path
    fusion_pt: Path
    fusion_onnx: Path
    xgb_json: Path
    lgb_txt: Path
    scaler_pkl: Path
    metadata_json: Path
    regression_check_json: Path


def export_paths(cfg: dict[str, Any]) -> ExportPaths:
    models_dir = Path(cfg["paths"]["models_dir"])
    inf = cfg.get("inference", {})
    return ExportPaths(
        models_dir=models_dir,
        fusion_pt=models_dir / Path(inf.get("model_pt", "fusion_final.pt")).name,
        fusion_onnx=models_dir / "fusion_final.onnx",
        xgb_json=models_dir / Path(inf.get("xgb_json", "xgb_final.json")).name,
        lgb_txt=models_dir / "lgb_final.txt",
        scaler_pkl=models_dir / Path(inf.get("scaler_pkl", "scaler.pkl")).name,
        metadata_json=models_dir / Path(inf.get("metadata_json", "metadata.json")).name,
        regression_check_json=models_dir / "regression_check.json",
    )


def _export_fold_and_seeds(cfg: dict[str, Any]) -> tuple[int, list[int]]:
    exp = cfg.get("export", {})
    fold = int(exp.get("fold", cfg.get("optuna", {}).get("fusion_tune_fold", 0)))
    seeds = list(exp.get("seeds", cfg.get("fusion", {}).get("seeds", [42, 7, 123])))
    return fold, [int(s) for s in seeds]


def _band_order(cfg: dict[str, Any]) -> list[str]:
    sat = cfg.get("satellite", {})
    bands = list(sat.get("bands_rgb", ["B4", "B3", "B2"]))
    optional = list(sat.get("optional_bands", []))
    extras = [b for b in ("aod_047", "aod_055", "s5p_no2", "s5p_co", "s5p_aer_ai") if b not in bands]
    return bands + optional + extras


def _fit_tree_imputer(frame: pd.DataFrame, feature_cols: list[str], train_idx: list[int]) -> dict[str, Any]:
    from sklearn.impute import SimpleImputer

    imp = SimpleImputer(strategy="median")
    imp.fit(frame.iloc[train_idx][feature_cols].to_numpy(dtype=float))
    return {"strategy": "median", "statistics": imp.statistics_.tolist()}


def _train_tree_models(
    frame: pd.DataFrame,
    feature_cols: list[str],
    train_idx: list[int],
    cfg: dict[str, Any],
):
    from sklearn.impute import SimpleImputer

    imp = SimpleImputer(strategy="median")
    X = imp.fit_transform(frame.iloc[train_idx][feature_cols].to_numpy(dtype=float))
    y = frame.iloc[train_idx]["pm25"].to_numpy(dtype=float)
    import lightgbm as lgb
    import xgboost as xgb

    xgb_model = xgb.XGBRegressor(**xgboost_params(cfg))
    xgb_model.fit(X, y)
    lgb_model = lgb.LGBMRegressor(**lightgbm_params(cfg))
    lgb_model.fit(X, y)
    return imp, xgb_model, lgb_model


def export_models(
    cfg: dict[str, Any],
    *,
    smoke_test: bool = False,
    export_onnx: bool = False,
) -> ExportPaths:
    paths = export_paths(cfg)
    paths.models_dir.mkdir(parents=True, exist_ok=True)
    repo = Path(cfg["_repo_root"])

    frame = load_dataset_indexed(cfg)
    feature_cols = tabular_feature_cols_for_cfg(frame)
    fold, seeds = _export_fold_and_seeds(cfg)
    split = load_split_payload(Path(cfg["paths"]["splits_dir"]), "leave_station_out", fold)
    train_idx = list(split["train_idx"])
    if smoke_test:
        train_idx = train_idx[: min(80, len(train_idx))]
        seeds = seeds[:1]

    tabular = TabularPreprocessor.fit(frame, train_idx, feature_cols)
    band_mean, band_std = compute_band_statistics(frame, train_idx, max_samples=64 if smoke_test else None)
    train_cfg = cfg["training"]
    fusion_cfg = cfg.get("fusion", {})
    backbone = resolve_backbone_name(train_cfg.get("image_backbone", "efficientnet_b0"))
    log1p = bool(train_cfg.get("log1p_target", False))

    state_dicts: list[dict[str, Any]] = []
    in_chans = infer_in_channels(frame.iloc[train_idx[0]]["patch_path"])
    model_config = {
        "backbone_name": backbone,
        "in_chans": in_chans,
        "tabular_dim": len(feature_cols),
        "image_embed_dim": int(fusion_cfg.get("image_embed_dim", 256)),
        "tabular_hidden": int(fusion_cfg.get("tabular_hidden", 128)),
        "tabular_embed_dim": int(fusion_cfg.get("tabular_embed_dim", 128)),
        "fusion_hidden": int(fusion_cfg.get("fusion_hidden", 64)),
        "dropout": float(train_cfg.get("dropout", 0.2)),
        "log1p_target": log1p,
    }

    device = torch.device("cpu")
    for seed in seeds:
        model = FusionModel(
            backbone_name=backbone,
            in_chans=in_chans,
            tabular_dim=len(feature_cols),
            image_embed_dim=model_config["image_embed_dim"],
            tabular_hidden=model_config["tabular_hidden"],
            tabular_embed_dim=model_config["tabular_embed_dim"],
            fusion_hidden=model_config["fusion_hidden"],
            dropout=model_config["dropout"],
            predict_no2=False,
            predict_aqi_category=False,
            modality_dropout_p=0.0,
        )
        ckpt = fusion_checkpoint_dir(cfg, "leave_station_out", fold, seed) / "best.pt"
        if not ckpt.is_file():
            raise FileNotFoundError(f"Missing checkpoint for export: {ckpt}")
        payload = load_checkpoint(ckpt, model, None, None)
        if payload.get("band_mean") is not None:
            band_mean = np.asarray(payload["band_mean"], dtype=np.float32)
            band_std = np.asarray(payload["band_std"], dtype=np.float32)
        state_dicts.append(model.state_dict())

    torch.save(
        {
            "format_version": 1,
            "seeds": seeds,
            "export_fold": fold,
            "state_dicts": state_dicts,
            "model_config": model_config,
            "band_mean": band_mean.astype(np.float32).tolist(),
            "band_std": band_std.astype(np.float32).tolist(),
            "tabular_state": tabular.state_dict(),
        },
        paths.fusion_pt,
    )

    with paths.scaler_pkl.open("wb") as f:
        pickle.dump(tabular, f)

    _tree_imp, xgb_model, lgb_model = _train_tree_models(frame, feature_cols, train_idx, cfg)
    xgb_model.get_booster().save_model(str(paths.xgb_json))
    lgb_model.booster_.save_model(str(paths.lgb_txt))

    weights = load_blend_weights(cfg)
    if weights is None:
        weights = {MODEL_ORDER[0]: 1.0, MODEL_ORDER[1]: 0.0, MODEL_ORDER[2]: 0.0}

    headline_metrics: dict[str, Any] = {}
    headline_path = Path(cfg["paths"]["report_dir"]) / "headline_metrics.csv"
    if headline_path.is_file():
        row = pd.read_csv(headline_path).iloc[0].to_dict()
        headline_metrics = {k: row[k] for k in row if k in ("rmse", "mae", "r2", "pearson_r", "category_accuracy", "n")}

    dates_cfg = cfg.get("dates", {})
    metadata = {
        "format_version": 1,
        "project": cfg.get("project", {}).get("name"),
        "region": cfg.get("project", {}).get("region"),
        "git_hash": git_hash(repo),
        "training_date_range": {"start": dates_cfg.get("start"), "end": dates_cfg.get("end")},
        "export_protocol": "leave_station_out",
        "export_fold": fold,
        "seeds": seeds,
        "feature_cols": feature_cols,
        "band_order": _band_order(cfg),
        "band_mean": band_mean.astype(float).tolist(),
        "band_std": band_std.astype(float).tolist(),
        "cpcb_breakpoints": list(breakpoints_from_config(cfg.get("cpcb", {}))),
        "blend_weights": weights,
        "model_files": {
            "fusion_pt": paths.fusion_pt.name,
            "xgb_json": paths.xgb_json.name,
            "lgb_txt": paths.lgb_txt.name,
            "scaler_pkl": paths.scaler_pkl.name,
        },
        "headline_metrics_strict_blend": headline_metrics,
        "tree_imputer": _fit_tree_imputer(frame, feature_cols, train_idx),
    }
    paths.metadata_json.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    if export_onnx and len(state_dicts) == 1:
        _export_onnx(model, paths.fusion_onnx, in_chans, len(feature_cols))

    _write_regression_check(cfg, paths, frame, feature_cols, fold)
    return paths


def _export_onnx(model: FusionModel, path: Path, in_chans: int, tab_dim: int) -> None:
    class _OnnxWrapper(torch.nn.Module):
        def __init__(self, inner: FusionModel) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, image: torch.Tensor, tabular: torch.Tensor) -> torch.Tensor:
            return self.inner(image, tabular, training=False)["pm25"]

    wrapper = _OnnxWrapper(model.eval())
    dummy_img = torch.randn(1, in_chans, 128, 128)
    dummy_tab = torch.randn(1, tab_dim)
    torch.onnx.export(
        wrapper,
        (dummy_img, dummy_tab),
        str(path),
        input_names=["image", "tabular"],
        output_names=["pm25"],
        dynamic_axes={"image": {0: "batch"}, "tabular": {0: "batch"}, "pm25": {0: "batch"}},
        opset_version=17,
    )


def _write_regression_check(
    cfg: dict[str, Any],
    paths: ExportPaths,
    frame: pd.DataFrame,
    feature_cols: list[str],
    fold: int,
) -> None:
    from aqi.inference import InferenceEngine

    report_pred = Path(cfg["paths"]["report_dir"]) / "strict_test_predictions.parquet"
    samples: list[dict[str, Any]] = []
    n_check = 3

    if report_pred.is_file():
        pred_frame = pd.read_parquet(report_pred)
        sub = pred_frame[pred_frame["fold"] == fold].head(n_check)
        for _, row in sub.iterrows():
            m = frame[(frame["station_id"] == row["station_id"]) & (frame["date"] == row["date"])]
            if m.empty:
                continue
            idx = int(m.index[0])
            patch = load_patch_npy(Path(m.iloc[0]["patch_path"])).astype(np.float32)
            tab = {c: float(m.iloc[0][c]) if c in m.columns and pd.notna(m.iloc[0][c]) else float("nan") for c in feature_cols}
            samples.append(
                {
                    "station_id": str(row["station_id"]),
                    "date": str(row["date"]),
                    "patch_npy": patch.tolist(),
                    "tabular": tab,
                    "report_blend_pm25": float(row["pred_blend"]),
                }
            )
    elif not frame.empty and "patch_path" in frame.columns:
        for idx in list(frame.index)[:n_check]:
            row = frame.iloc[idx]
            patch = load_patch_npy(Path(row["patch_path"])).astype(np.float32)
            tab = {c: float(row[c]) if c in row.index and pd.notna(row[c]) else float("nan") for c in feature_cols}
            samples.append({"row_index": int(idx), "patch_npy": patch.tolist(), "tabular": tab})

    engine = InferenceEngine(models_dir=paths.models_dir)
    check_rows: list[dict[str, Any]] = []
    for sample in samples:
        patch = np.asarray(sample["patch_npy"], dtype=np.float32)
        out = engine.predict(patch, sample["tabular"])
        check_rows.append(
            {
                "station_id": sample.get("station_id"),
                "date": sample.get("date"),
                "row_index": sample.get("row_index"),
                "tabular": sample.get("tabular"),
                "report_blend_pm25": sample.get("report_blend_pm25"),
                "expected_pm25": out["pm25"],
                "aqi_category": out["aqi_category"],
                "uncertainty": out.get("uncertainty"),
            }
        )

    paths.regression_check_json.write_text(json.dumps({"samples": check_rows}, indent=2), encoding="utf-8")