"""Stage 8 fusion training orchestration."""

from __future__ import annotations

import json
import time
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
from aqi.data.transforms import NoAugment, SatelliteTrainAugment
from aqi.models.fusion import FusionModel
from aqi.models.image_branch import infer_in_channels, resolve_backbone_name
from aqi.train.baselines import tabular_feature_columns
from aqi.train.callbacks import EarlyStopping
from aqi.train.fusion_loop import evaluate_pm25, train_one_epoch
from aqi.train.image_only import load_checkpoint, save_checkpoint
from aqi.train.losses import huber_loss
from aqi.train.loop import cosine_warmup_scheduler
from aqi.train.run_logger import append_epoch_log, init_run_dir, save_curves, save_json


def fusion_checkpoint_dir(cfg: dict[str, Any], protocol: str, fold: int | None, seed: int) -> Path:
    drive = Path(cfg["paths"]["drive_root"])
    backbone = resolve_backbone_name(cfg["training"]["image_backbone"])
    fold_part = f"fold_{fold}" if fold is not None and fold >= 0 else "na"
    return drive / "checkpoints" / "fusion" / protocol / fold_part / f"seed_{seed}" / backbone


def _set_backbone_trainable(model: FusionModel, trainable: bool) -> None:
    for param in model.image_backbone.parameters():
        param.requires_grad = trainable


def _build_optimizer(
    model: FusionModel,
    *,
    lr_heads: float,
    lr_backbone: float,
    weight_decay: float,
    train_backbone: bool,
) -> torch.optim.Optimizer:
    if train_backbone:
        params = [
            {"params": list(model.backbone_parameters()), "lr": lr_backbone},
            {"params": list(model.head_parameters()), "lr": lr_heads},
        ]
    else:
        params = [{"params": list(model.head_parameters()), "lr": lr_heads}]
    return torch.optim.AdamW(params, weight_decay=weight_decay)


def _repeat_to_at_least(indices: list[int], n: int) -> list[int]:
    out = list(indices)
    while len(out) < n and indices:
        out = out + indices
    return out[:n]


def train_fusion_job(
    cfg: dict[str, Any],
    *,
    protocol: str,
    fold: int | None,
    seed: int,
    smoke_test: bool,
    resume: bool,
    run_dir: Path,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_cfg = cfg["training"]
    fusion_cfg = cfg.get("fusion", {})
    frame = load_dataset_indexed(cfg)
    split = load_split_payload(Path(cfg["paths"]["splits_dir"]), protocol, fold)
    train_idx = list(split["train_idx"])
    val_idx = list(split["val_idx"])
    test_idx = list(split["test_idx"])

    if smoke_test:
        train_idx = _repeat_to_at_least(train_idx, 64)
        val_idx = val_idx[:16]
        test_idx = test_idx[:16]

    feature_cols = tabular_feature_columns(frame)
    tabular = TabularPreprocessor.fit(frame, train_idx, feature_cols)
    band_mean, band_std = compute_band_statistics(frame, train_idx, max_samples=64 if smoke_test else None)
    backbone = resolve_backbone_name(train_cfg.get("image_backbone", "efficientnet_b0"))
    in_chans = infer_in_channels(frame.iloc[train_idx[0]]["patch_path"])

    log1p = bool(train_cfg.get("log1p_target", False))
    cache_patches = bool(train_cfg.get("cache_patches", True))
    train_ds = FusionDataset(
        frame,
        train_idx,
        band_mean,
        band_std,
        tabular,
        log1p_target=log1p,
        predict_no2=bool(fusion_cfg.get("predict_no2", False)),
        predict_aqi_category=bool(fusion_cfg.get("predict_aqi_category", False)),
        transform=SatelliteTrainAugment(),
        cache_patches=cache_patches,
    )
    val_ds = FusionDataset(
        frame,
        val_idx,
        band_mean,
        band_std,
        tabular,
        log1p_target=log1p,
        predict_no2=bool(fusion_cfg.get("predict_no2", False)),
        predict_aqi_category=bool(fusion_cfg.get("predict_aqi_category", False)),
        transform=NoAugment(),
        cache_patches=cache_patches,
    )
    test_ds = FusionDataset(
        frame,
        test_idx,
        band_mean,
        band_std,
        tabular,
        log1p_target=log1p,
        predict_no2=bool(fusion_cfg.get("predict_no2", False)),
        predict_aqi_category=bool(fusion_cfg.get("predict_aqi_category", False)),
        transform=NoAugment(),
        cache_patches=cache_patches,
    )

    batch_size = min(int(train_cfg.get("batch_size", 32)), 16 if smoke_test else 10_000)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FusionModel(
        backbone_name=backbone,
        in_chans=in_chans,
        tabular_dim=len(feature_cols),
        image_embed_dim=int(fusion_cfg.get("image_embed_dim", 256)),
        tabular_hidden=int(fusion_cfg.get("tabular_hidden", 128)),
        tabular_embed_dim=int(fusion_cfg.get("tabular_embed_dim", 128)),
        fusion_hidden=int(fusion_cfg.get("fusion_hidden", 64)),
        dropout=float(train_cfg.get("dropout", 0.2)),
        predict_no2=bool(fusion_cfg.get("predict_no2", False)),
        predict_aqi_category=bool(fusion_cfg.get("predict_aqi_category", False)),
        modality_dropout_p=float(fusion_cfg.get("modality_dropout_p", 0.0)),
    ).to(device)

    huber = huber_loss(float(train_cfg.get("huber_delta", 1.0)))
    use_amp = bool(train_cfg.get("use_amp", True)) and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    freeze_epochs = 1 if smoke_test else int(train_cfg.get("freeze_backbone_epochs", 5))
    max_epochs = 1 if smoke_test else int(train_cfg.get("max_epochs", 50))
    lr_heads = float(train_cfg.get("learning_rate_heads", 1e-3))
    lr_backbone = float(train_cfg.get("learning_rate_backbone", 1e-4))
    wd = float(train_cfg.get("weight_decay", 1e-4))
    ckpt_dir = fusion_checkpoint_dir(cfg, protocol, fold, seed)

    t0 = time.perf_counter()
    global_epoch = 0
    early = EarlyStopping(patience=int(train_cfg.get("early_stopping_patience", 8)))
    best_val = float("inf")

    phases = [
        ("freeze", freeze_epochs, False),
        ("finetune", max(0, max_epochs - freeze_epochs), True),
    ]
    if smoke_test:
        phases = [("freeze", 1, False)]

    for phase_name, phase_epochs, train_backbone in phases:
        _set_backbone_trainable(model, train_backbone)
        optimizer = _build_optimizer(
            model,
            lr_heads=lr_heads,
            lr_backbone=lr_backbone,
            weight_decay=wd,
            train_backbone=train_backbone,
        )
        scheduler = cosine_warmup_scheduler(
            optimizer,
            warmup_epochs=int(train_cfg.get("warmup_epochs", 3)) if not smoke_test else 0,
            max_epochs=max(1, phase_epochs),
            steps_per_epoch=max(1, len(train_loader)),
        )
        for _ in range(phase_epochs):
            if early.should_stop:
                break
            train_loss = train_one_epoch(
                model,
                train_loader,
                optimizer,
                huber,
                fusion_cfg,
                device,
                scaler,
                use_amp=use_amp,
                scheduler=scheduler,
            )
            val_metrics = evaluate_pm25(model, val_loader, device, log1p_target=log1p, use_amp=use_amp)
            global_epoch += 1
            append_epoch_log(
                run_dir,
                {
                    "epoch": global_epoch,
                    "phase": phase_name,
                    "train_loss": train_loss,
                    "val_rmse": val_metrics["rmse"],
                },
            )
            if early.step(val_metrics["rmse"]):
                best_val = val_metrics["rmse"]
                meta = {
                    "protocol": protocol,
                    "fold": fold,
                    "seed": seed,
                    "phase": phase_name,
                }
                save_checkpoint(
                    ckpt_dir / "best.pt",
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=global_epoch,
                    band_mean=band_mean,
                    band_std=band_std,
                    meta={
                        **meta,
                        "tabular": tabular.state_dict(),
                        "feature_cols": feature_cols,
                    },
                )
    elapsed = time.perf_counter() - t0
    best_path = ckpt_dir / "best.pt"
    if best_path.is_file():
        load_checkpoint(best_path, model, None, None)

    test_metrics = evaluate_pm25(model, test_loader, device, log1p_target=log1p, use_amp=use_amp)
    save_curves(run_dir)

    return {
        "protocol": protocol,
        "fold": fold if fold is not None else -1,
        "seed": seed,
        "backbone": backbone,
        "train_seconds": round(elapsed, 2),
        "epochs_ran": global_epoch,
        "best_val_rmse": best_val,
        "checkpoint_path": str(best_path),
        **{f"test_{k}": v for k, v in test_metrics.items()},
    }


def fusion_job_complete(cfg: dict[str, Any], protocol: str, fold: int | None, seed: int) -> bool:
    ckpt = fusion_checkpoint_dir(cfg, protocol, fold, seed) / "best.pt"
    if not ckpt.is_file():
        return False
    metrics_path = Path(cfg["paths"]["metrics_dir"]) / "fusion.csv"
    if not metrics_path.is_file():
        return False
    df = pd.read_csv(metrics_path)
    fold_val = int(fold) if fold is not None else -1
    mask = (
        (df["protocol"].astype(str) == protocol)
        & (pd.to_numeric(df["fold"], errors="coerce").fillna(-1).astype(int) == fold_val)
        & (pd.to_numeric(df["seed"], errors="coerce").astype(int) == int(seed))
    )
    return bool(mask.any())


def run_fusion_training(
    cfg: dict[str, Any],
    *,
    jobs: list[tuple[str, int | None, int]],
    smoke_test: bool,
    resume: bool,
    run_id: str,
) -> pd.DataFrame:
    run_dir = init_run_dir(cfg, run_id)
    rows: list[dict[str, Any]] = []
    for protocol, fold, seed in jobs:
        if resume and fusion_job_complete(cfg, protocol, fold, seed):
            continue
        row = train_fusion_job(
            cfg,
            protocol=protocol,
            fold=fold,
            seed=seed,
            smoke_test=smoke_test,
            resume=resume,
            run_dir=run_dir,
        )
        rows.append(row)
    metrics_path = Path(cfg["paths"]["metrics_dir"]) / "fusion.csv"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows and resume and metrics_path.is_file():
        return pd.read_csv(metrics_path)
    df = pd.DataFrame(rows)
    if resume and metrics_path.is_file():
        prev = pd.read_csv(metrics_path)
        key_cols = ["protocol", "fold", "seed"]
        merged = pd.concat([prev, df], ignore_index=True).drop_duplicates(subset=key_cols, keep="last")
        merged.to_csv(metrics_path, index=False)
        df = merged
    else:
        df.to_csv(metrics_path, index=False)
    save_json(run_dir / "fusion_metrics.json", {"rows": rows})
    return df