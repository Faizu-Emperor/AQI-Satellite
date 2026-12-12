"""Stage 9 ablation runner."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from aqi.ablations.definitions import ablation_jobs, columns_for_groups, list_ablation_specs
from aqi.ablations.figures import save_ablation_bar_chart
from aqi.data.ablation_dataset import AblationDataset
from aqi.data.dataset import compute_band_statistics
from aqi.data.splits import load_dataset_indexed, load_split_payload
from aqi.data.tabular_preprocess import TabularPreprocessor
from aqi.data.transforms import NoAugment, SatelliteTrainAugment
from aqi.models.ablation import build_ablation_model
from aqi.models.fusion import FusionModel
from aqi.models.image_branch import infer_in_channels, resolve_backbone_name
from aqi.train.ablation_loop import eval_ablation_pm25, train_ablation_epoch
from aqi.train.baselines import train_eval_split
from aqi.train.baselines import get_model_factories as baseline_factories
from aqi.train.callbacks import EarlyStopping
from aqi.train.fusion import _build_optimizer, _repeat_to_at_least, _set_backbone_trainable
from aqi.train.image_only import load_checkpoint, save_checkpoint
from aqi.train.losses import huber_loss
from aqi.train.loop import cosine_warmup_scheduler


MANIFEST_COLUMNS = [
    "ablation_id",
    "fold",
    "seed",
    "status",
    "test_rmse",
    "test_mae",
    "test_r2",
    "test_category_accuracy",
    "test_within_1_category_accuracy",
    "train_seconds",
    "checkpoint_path",
    "error",
]


def manifest_path(cfg: dict[str, Any]) -> Path:
    abl = cfg.get("ablations", {})
    name = abl.get("manifest_file", "ablations_manifest.csv")
    return Path(cfg["paths"]["metrics_dir"]) / name


def load_manifest(cfg: dict[str, Any]) -> pd.DataFrame:
    path = manifest_path(cfg)
    if not path.is_file():
        return pd.DataFrame(columns=MANIFEST_COLUMNS)
    frame = pd.read_csv(path)
    for col in MANIFEST_COLUMNS:
        if col not in frame.columns:
            frame[col] = pd.NA
    return frame[MANIFEST_COLUMNS]


def save_manifest(frame: pd.DataFrame, cfg: dict[str, Any]) -> None:
    path = manifest_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame[MANIFEST_COLUMNS].to_csv(path, index=False)


def upsert_manifest(frame: pd.DataFrame, row: dict[str, Any]) -> pd.DataFrame:
    row = {k: row.get(k, pd.NA) for k in MANIFEST_COLUMNS}
    key = (row["ablation_id"], int(row["fold"]), int(row["seed"]))
    if frame.empty:
        return pd.DataFrame([row])
    keys = frame.apply(lambda r: (r["ablation_id"], int(r["fold"]), int(r["seed"])), axis=1)
    frame = frame.loc[keys != key]
    return pd.concat([frame, pd.DataFrame([row])], ignore_index=True)


def is_done(manifest: pd.DataFrame, ab_id: str, fold: int, seed: int) -> bool:
    if manifest.empty:
        return False
    match = manifest[
        (manifest["ablation_id"] == ab_id)
        & (manifest["fold"] == fold)
        & (manifest["seed"] == seed)
        & (manifest["status"] == "ok")
    ]
    return len(match) > 0


def ckpt_dir(cfg: dict[str, Any], ab_id: str, fold: int, seed: int) -> Path:
    drive = Path(cfg["paths"]["drive_root"])
    return drive / "checkpoints" / "ablations" / ab_id / f"fold_{fold}" / f"seed_{seed}"


def run_xgboost_ablation(
    frame: pd.DataFrame,
    feature_cols: list[str],
    train_idx: list[int],
    val_idx: list[int],
    test_idx: list[int],
    seed: int,
    cfg: dict[str, Any],
) -> dict[str, float]:
    factories = baseline_factories(cfg)
    # Pin RNG via xgb random_state in factory; re-seed numpy
    np.random.seed(seed)
    return train_eval_split(
        frame,
        feature_cols,
        train_idx,
        test_idx,
        "xgboost",
        factories["xgboost"],
        scale=False,
    )


def train_nn_ablation(
    cfg: dict[str, Any],
    spec: dict[str, Any],
    frame: pd.DataFrame,
    *,
    ab_id: str,
    fold: int,
    seed: int,
    tabular_cols: list[str],
    smoke_test: bool,
) -> tuple[dict[str, float], str, float]:
    train_cfg = cfg["training"]
    fusion_cfg = cfg.get("fusion", {})
    split = load_split_payload(Path(cfg["paths"]["splits_dir"]), "leave_station_out", fold)
    train_idx = list(split["train_idx"])
    val_idx = list(split["val_idx"])
    test_idx = list(split["test_idx"])
    if smoke_test:
        train_idx = _repeat_to_at_least(train_idx, 64)
        val_idx = val_idx[:16]
        test_idx = test_idx[:16]

    use_image = bool(spec.get("use_image", False))
    tabular = TabularPreprocessor.fit(frame, train_idx, tabular_cols) if tabular_cols else None
    band_mean = band_std = None
    if use_image:
        band_mean, band_std = compute_band_statistics(frame, train_idx, max_samples=64 if smoke_test else None)

    log1p = bool(train_cfg.get("log1p_target", False))
    cache_patches = bool(train_cfg.get("cache_patches", True))
    train_ds = AblationDataset(
        frame,
        train_idx,
        use_image=use_image,
        band_mean=band_mean,
        band_std=band_std,
        tabular=tabular,
        log1p_target=log1p,
        transform=SatelliteTrainAugment() if use_image else None,
        cache_patches=cache_patches,
    )
    val_ds = AblationDataset(
        frame,
        val_idx,
        use_image=use_image,
        band_mean=band_mean,
        band_std=band_std,
        tabular=tabular,
        log1p_target=log1p,
        transform=NoAugment() if use_image else None,
        cache_patches=cache_patches,
    )
    test_ds = AblationDataset(
        frame,
        test_idx,
        use_image=use_image,
        band_mean=band_mean,
        band_std=band_std,
        tabular=tabular,
        log1p_target=log1p,
        transform=NoAugment() if use_image else None,
        cache_patches=cache_patches,
    )

    batch_size = min(int(train_cfg.get("batch_size", 32)), 16 if smoke_test else 10_000)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    backbone = resolve_backbone_name(train_cfg.get("image_backbone", "efficientnet_b0"))
    in_chans = infer_in_channels(frame.iloc[train_idx[0]]["patch_path"]) if use_image else 3
    model = build_ablation_model(
        spec=spec,
        fusion_cfg=fusion_cfg,
        train_cfg=train_cfg,
        backbone=backbone,
        in_chans=in_chans,
        tabular_dim=len(tabular_cols),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    huber = huber_loss(float(train_cfg.get("huber_delta", 1.0)))
    use_amp = bool(train_cfg.get("use_amp", True)) and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    freeze_epochs = 1 if smoke_test else int(train_cfg.get("freeze_backbone_epochs", 5))
    max_epochs = 1 if smoke_test else int(train_cfg.get("max_epochs", 50))
    lr_heads = float(train_cfg.get("learning_rate_heads", 1e-3))
    lr_backbone = float(train_cfg.get("learning_rate_backbone", 1e-4))
    wd = float(train_cfg.get("weight_decay", 1e-4))
    early = EarlyStopping(patience=int(train_cfg.get("early_stopping_patience", 8)))

    t0 = time.perf_counter()
    global_epoch = 0
    best_path = ckpt_dir(cfg, ab_id, fold, seed) / "best.pt"
    best_path.parent.mkdir(parents=True, exist_ok=True)

    phases = [("freeze", freeze_epochs, False), ("finetune", max(0, max_epochs - freeze_epochs), True)]
    if smoke_test:
        phases = [("freeze", 1, False)]
    if not use_image:
        phases = [("tabular", max_epochs if not smoke_test else 1, True)]

    for phase_name, phase_epochs, train_backbone in phases:
        if isinstance(model, FusionModel):
            _set_backbone_trainable(model, train_backbone)
            optimizer = _build_optimizer(
                model,
                lr_heads=lr_heads,
                lr_backbone=lr_backbone,
                weight_decay=wd,
                train_backbone=train_backbone,
            )
        else:
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr_heads, weight_decay=wd)

        scheduler = cosine_warmup_scheduler(
            optimizer,
            warmup_epochs=0 if smoke_test else int(train_cfg.get("warmup_epochs", 3)),
            max_epochs=max(1, phase_epochs),
            steps_per_epoch=max(1, len(train_loader)),
        )
        for _ in range(phase_epochs):
            if early.should_stop:
                break
            train_ablation_epoch(
                model,
                train_loader,
                optimizer,
                huber,
                device,
                scaler,
                use_amp=use_amp,
                scheduler=scheduler,
            )
            val_metrics = eval_ablation_pm25(model, val_loader, device, log1p_target=log1p, use_amp=use_amp)
            global_epoch += 1
            if early.step(val_metrics["rmse"]):
                meta = {"ablation_id": ab_id, "fold": fold, "seed": seed, "tabular_cols": tabular_cols}
                save_checkpoint(
                    best_path,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=global_epoch,
                    band_mean=band_mean if band_mean is not None else np.zeros(1, dtype=np.float32),
                    band_std=band_std if band_std is not None else np.ones(1, dtype=np.float32),
                    meta=meta,
                )

    if best_path.is_file():
        load_checkpoint(best_path, model, None, None)
    test_metrics = eval_ablation_pm25(model, test_loader, device, log1p_target=log1p, use_amp=use_amp)
    elapsed = time.perf_counter() - t0
    return test_metrics, str(best_path), elapsed


def run_ablations(cfg: dict[str, Any], *, smoke_test: bool, resume: bool) -> pd.DataFrame:
    frame = load_dataset_indexed(cfg)
    specs = list_ablation_specs(cfg)
    abl_cfg = cfg.get("ablations", {})
    group_map = abl_cfg.get("feature_groups", {})
    include_missing = bool(abl_cfg.get("include_missing_indicators", True))

    manifest = load_manifest(cfg) if resume else pd.DataFrame(columns=MANIFEST_COLUMNS)

    for ab_id, fold, seed in ablation_jobs(cfg, smoke_test=smoke_test):
        if resume and is_done(manifest, ab_id, fold, seed):
            continue
        spec = specs[ab_id]
        torch.manual_seed(seed)
        np.random.seed(seed)
        try:
            groups = list(spec.get("tabular_groups", []))
            tabular_cols = columns_for_groups(frame, groups, group_map, include_missing=include_missing)
            if spec.get("model") == "xgboost":
                all_cols = columns_for_groups(
                    frame,
                    list(group_map.keys()),
                    group_map,
                    include_missing=include_missing,
                )
                split = load_split_payload(Path(cfg["paths"]["splits_dir"]), "leave_station_out", fold)
                t0 = time.perf_counter()
                metrics = run_xgboost_ablation(
                    frame,
                    all_cols,
                    split["train_idx"],
                    split["val_idx"],
                    split["test_idx"],
                    seed,
                    cfg,
                )
                ckpt = ""
                elapsed = time.perf_counter() - t0
            else:
                metrics, ckpt, elapsed = train_nn_ablation(
                    cfg,
                    spec,
                    frame,
                    ab_id=ab_id,
                    fold=fold,
                    seed=seed,
                    tabular_cols=tabular_cols,
                    smoke_test=smoke_test,
                )
            row = {
                "ablation_id": ab_id,
                "fold": fold,
                "seed": seed,
                "status": "ok",
                "test_rmse": metrics["rmse"],
                "test_mae": metrics["mae"],
                "test_r2": metrics["r2"],
                "test_category_accuracy": metrics["category_accuracy"],
                "test_within_1_category_accuracy": metrics["within_1_category_accuracy"],
                "train_seconds": round(elapsed, 2),
                "checkpoint_path": ckpt,
                "error": "",
            }
        except Exception as exc:  # noqa: BLE001
            row = {
                "ablation_id": ab_id,
                "fold": fold,
                "seed": seed,
                "status": "failed",
                "test_rmse": pd.NA,
                "test_mae": pd.NA,
                "test_r2": pd.NA,
                "test_category_accuracy": pd.NA,
                "test_within_1_category_accuracy": pd.NA,
                "train_seconds": pd.NA,
                "checkpoint_path": "",
                "error": str(exc)[:500],
            }
        manifest = upsert_manifest(manifest, row)
        save_manifest(manifest, cfg)

    metrics_csv = Path(cfg["paths"]["metrics_dir"]) / "ablations.csv"
    manifest.to_csv(metrics_csv, index=False)

    if not manifest.empty and (manifest["status"] == "ok").any():
        fig_path = Path(cfg["paths"]["figures_dir"]) / "ablations_rmse_bar.png"
        save_ablation_bar_chart(manifest[manifest["status"] == "ok"], fig_path)

    return manifest