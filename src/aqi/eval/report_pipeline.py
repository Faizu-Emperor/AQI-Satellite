"""Stage 12 evaluation + explainability orchestration."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from aqi.data.dataset import compute_band_statistics
from aqi.data.fusion_dataset import FusionDataset
from aqi.data.splits import load_dataset_indexed, load_split_payload
from aqi.data.tabular_preprocess import TabularPreprocessor
from aqi.data.transforms import NoAugment
from aqi.ensemble.pipeline import _ensemble_seeds, _strict_folds
from aqi.ensemble.tabular_models import tabular_feature_cols_for_cfg
from aqi.eval.breakdowns import add_breakdown_columns
from aqi.eval.figures import (
    plot_confusion_matrix,
    plot_pred_vs_actual,
    plot_residuals_by_month,
    plot_timeseries_stations,
    plot_xgb_importance,
)
from aqi.eval.gradcam import save_gradcam_samples
from aqi.eval.metrics import category_confusion_df, metrics_by_group, regression_metrics
from aqi.eval.report_writer import write_results_md
from aqi.eval.shap_utils import fit_xgb_for_explain, save_shap_summary, xgb_gain_importance
from aqi.eval.strict_predictions import collect_strict_test_predictions
from aqi.models.fusion import FusionModel
from aqi.models.image_branch import infer_in_channels, resolve_backbone_name
from aqi.train.baselines import tabular_feature_columns
from aqi.train.fusion import fusion_checkpoint_dir
from aqi.train.image_only import load_checkpoint


@dataclass
class ReportArtifacts:
    report_dir: Path
    results_md: Path
    headline: dict[str, float]


def _top_stations(frame: pd.DataFrame, n: int) -> list[str]:
    counts = frame.groupby("station_id").size().sort_values(ascending=False)
    return [str(s) for s in counts.head(n).index.tolist()]


def _prepare_gradcam_samples(
    cfg: dict[str, Any],
    pred_frame: pd.DataFrame,
    *,
    n_samples: int,
    fold: int,
    seed: int,
    device: torch.device,
) -> tuple[FusionModel | None, list[tuple[torch.Tensor, torch.Tensor, str]]]:
    frame = load_dataset_indexed(cfg)
    split = load_split_payload(Path(cfg["paths"]["splits_dir"]), "leave_station_out", fold)
    train_idx = list(split["train_idx"])
    sample_rows = pred_frame[pred_frame["fold"] == fold].head(n_samples)
    if sample_rows.empty:
        sample_rows = pred_frame.head(n_samples)
    match_idx: list[int] = []
    for _, row in sample_rows.iterrows():
        m = frame[(frame["station_id"] == row["station_id"]) & (frame["date"] == row["date"])]
        if not m.empty:
            match_idx.append(int(m.index[0]))
    if not match_idx:
        return None, []  # type: ignore[return-value]

    feature_cols = tabular_feature_columns(frame)
    tabular = TabularPreprocessor.fit(frame, train_idx, feature_cols)
    band_mean, band_std = compute_band_statistics(frame, train_idx, max_samples=64)
    train_cfg = cfg["training"]
    fusion_cfg = cfg.get("fusion", {})
    backbone = resolve_backbone_name(train_cfg.get("image_backbone", "efficientnet_b0"))
    in_chans = infer_in_channels(frame.iloc[train_idx[0]]["patch_path"])
    model = FusionModel(
        backbone_name=backbone,
        in_chans=in_chans,
        tabular_dim=len(feature_cols),
        image_embed_dim=int(fusion_cfg.get("image_embed_dim", 256)),
        tabular_hidden=int(fusion_cfg.get("tabular_hidden", 128)),
        tabular_embed_dim=int(fusion_cfg.get("tabular_embed_dim", 128)),
        fusion_hidden=int(fusion_cfg.get("fusion_hidden", 64)),
        dropout=float(train_cfg.get("dropout", 0.2)),
        predict_no2=False,
        predict_aqi_category=False,
        modality_dropout_p=0.0,
    ).to(device)
    ckpt = fusion_checkpoint_dir(cfg, "leave_station_out", fold, seed) / "best.pt"
    load_checkpoint(ckpt, model, None, None)
    model.eval()

    ds = FusionDataset(
        frame,
        match_idx,
        band_mean,
        band_std,
        tabular,
        log1p_target=bool(train_cfg.get("log1p_target", False)),
        predict_no2=False,
        predict_aqi_category=False,
        transform=NoAugment(),
    )
    loader = DataLoader(ds, batch_size=1, shuffle=False)
    out: list[tuple[torch.Tensor, torch.Tensor, str]] = []
    for i, batch in enumerate(loader):
        sid = str(sample_rows.iloc[i]["station_id"])
        dt = str(sample_rows.iloc[i]["date"])[:10]
        tag = f"fold{fold}_{sid}_{dt}"
        out.append((batch["image"][0].cpu(), batch["tabular"][0].cpu(), tag))
    return model, out


def run_evaluation_report(
    cfg: dict[str, Any],
    *,
    smoke_test: bool = False,
    skip_gradcam: bool = False,
    skip_shap: bool = False,
) -> ReportArtifacts:
    report_dir = Path(cfg["paths"]["report_dir"])
    fig_dir = report_dir / "figures"
    report_dir.mkdir(parents=True, exist_ok=True)

    pred_frame, weights = collect_strict_test_predictions(cfg, smoke_test=smoke_test)
    pred_frame = add_breakdown_columns(pred_frame, cfg)
    pred_path = report_dir / "strict_test_predictions.parquet"
    pred_frame.to_parquet(pred_path, index=False)

    y = pred_frame["pm25_true"].to_numpy(dtype=float)
    pred = pred_frame["pred_blend"].to_numpy(dtype=float)
    headline = regression_metrics(y, pred)

    cm = category_confusion_df(y, pred)
    cm.to_csv(report_dir / "confusion_matrix.csv")
    overall = pd.DataFrame([{**headline, "n": len(pred_frame), "model": "blend"}])
    overall.to_csv(report_dir / "headline_metrics.csv", index=False)

    eval_cfg = cfg.get("evaluation", {})
    min_n = 3 if smoke_test else int(eval_cfg.get("breakdown_min_count", 5))

    by_station = metrics_by_group(pred_frame, "station_id", min_count=min_n)
    by_season = metrics_by_group(pred_frame, "season", min_count=min_n)
    by_cloud = metrics_by_group(pred_frame, "cloud_bin", min_count=min_n)
    by_cat = metrics_by_group(pred_frame, "true_category", min_count=min_n)

    by_station.to_csv(report_dir / "breakdown_by_station.csv", index=False)
    by_season.to_csv(report_dir / "breakdown_by_season.csv", index=False)
    by_cloud.to_csv(report_dir / "breakdown_by_cloud_bin.csv", index=False)
    by_cat.to_csv(report_dir / "breakdown_by_true_category.csv", index=False)

    plot_pred_vs_actual(pred_frame, fig_dir / "pred_vs_actual.png")
    plot_residuals_by_month(pred_frame, fig_dir / "residuals_by_month.png")
    plot_confusion_matrix(pred_frame, fig_dir / "confusion_matrix.png")

    n_ts = 1 if smoke_test else int(eval_cfg.get("timeseries_n_stations", 3))
    stations = _top_stations(pred_frame, n_ts)
    plot_timeseries_stations(pred_frame, stations, fig_dir / "timeseries_stations.png")

    (report_dir / "blend_weights.json").write_text(json.dumps(weights, indent=2), encoding="utf-8")

    frame = load_dataset_indexed(cfg)
    feature_cols = tabular_feature_cols_for_cfg(frame)
    fold0 = load_split_payload(Path(cfg["paths"]["splits_dir"]), "leave_station_out", 0)
    train_idx = list(fold0["train_idx"])
    if smoke_test:
        train_idx = train_idx[: min(120, len(train_idx))]

    xgb_model, imputer = fit_xgb_for_explain(frame, feature_cols, train_idx, cfg)
    imp = xgb_gain_importance(xgb_model, feature_cols)
    imp.sort_values(ascending=False).rename("gain").to_csv(report_dir / "xgboost_feature_importance.csv")
    plot_xgb_importance(imp, fig_dir / "xgboost_feature_importance.png")

    shap_path = None
    if not skip_shap:
        shap_n = 30 if smoke_test else int(eval_cfg.get("shap_explain_samples", 100))
        explain_idx = train_idx[:shap_n]
        shap_path = save_shap_summary(
            xgb_model,
            imputer,
            frame,
            feature_cols,
            explain_idx,
            fig_dir / "shap_summary.png",
        )

    gradcam_paths: list[Path] = []
    if not skip_gradcam:
        grad_n = 2 if smoke_test else int(eval_cfg.get("gradcam_samples", 6))
        seed = _ensemble_seeds(cfg)[0]
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try:
            cam_model, samples = _prepare_gradcam_samples(
                cfg, pred_frame, n_samples=grad_n, fold=_strict_folds(cfg, smoke_test)[0], seed=seed, device=device
            )
            if cam_model is not None and samples:
                gradcam_paths = save_gradcam_samples(cam_model, samples, fig_dir / "gradcam", device=device)
        except (ImportError, FileNotFoundError, RuntimeError) as exc:
            (report_dir / "gradcam_skipped.txt").write_text(str(exc), encoding="utf-8")

    refs = _load_reference_tables(cfg)
    results_md = report_dir / "results.md"
    write_results_md(
        results_md,
        cfg=cfg,
        headline=headline,
        weights=weights,
        refs=refs,
        pred_frame=pred_frame,
        gradcam_paths=gradcam_paths,
        shap_path=shap_path,
        smoke_test=smoke_test,
    )

    return ReportArtifacts(report_dir=report_dir, results_md=results_md, headline=headline)


def _load_reference_tables(cfg: dict[str, Any]) -> dict[str, pd.DataFrame | None]:
    metrics_dir = Path(cfg["paths"]["metrics_dir"])
    out: dict[str, pd.DataFrame | None] = {}
    for name in ("baselines", "ablations", "ensemble"):
        path = metrics_dir / f"{name}.csv"
        out[name] = pd.read_csv(path) if path.is_file() else None
    ens_w = metrics_dir / "ensemble_weights.json"
    out["ensemble_verdict"] = json.loads(ens_w.read_text()) if ens_w.is_file() else None
    return out