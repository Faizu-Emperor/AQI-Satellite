"""Stage 7 image-only training orchestration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from aqi.data.dataset import PatchDataset, compute_band_statistics
from aqi.data.splits import load_dataset_indexed
from aqi.data.transforms import NoAugment, SatelliteTrainAugment
from aqi.models.image_branch import create_image_regressor, infer_in_channels, resolve_backbone_name
from aqi.train.callbacks import EarlyStopping
from aqi.train.losses import huber_loss
from aqi.train.loop import cosine_warmup_scheduler, evaluate, train_one_epoch
from aqi.train.run_logger import append_epoch_log, init_run_dir, save_curves, save_json


def _load_strict_split(splits_dir: Path, fold: int) -> dict[str, Any]:
    path = splits_dir / f"strict_fold_{fold}.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def checkpoint_dir(cfg: dict[str, Any], fold: int, backbone: str) -> Path:
    drive = Path(cfg["paths"]["drive_root"])
    return drive / "checkpoints" / "image_only" / f"fold_{fold}" / backbone


def latest_checkpoint(ckpt_dir: Path) -> Path | None:
    if not ckpt_dir.is_dir():
        return None
    files = sorted(ckpt_dir.glob("epoch_*.pt"))
    return files[-1] if files else None


def save_checkpoint(
    path: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    epoch: int,
    band_mean: np.ndarray,
    band_std: np.ndarray,
    meta: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "band_mean": band_mean,
            "band_std": band_std,
            "meta": meta,
        },
        path,
    )


def load_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    scheduler: torch.optim.lr_scheduler._LRScheduler | None,
) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model_state"])
    if optimizer and "optimizer_state" in payload:
        optimizer.load_state_dict(payload["optimizer_state"])
    if scheduler and "scheduler_state" in payload:
        scheduler.load_state_dict(payload["scheduler_state"])
    return payload


def train_image_fold(
    cfg: dict[str, Any],
    *,
    fold: int,
    smoke_test: bool,
    resume: bool,
    run_dir: Path,
) -> dict[str, Any]:
    train_cfg = cfg["training"]
    frame = load_dataset_indexed(cfg)
    split = _load_strict_split(Path(cfg["paths"]["splits_dir"]), fold)
    train_idx = list(split["train_idx"])
    val_idx = list(split["val_idx"])
    test_idx = list(split["test_idx"])

    if smoke_test:
        while len(train_idx) < 64 and train_idx:
            train_idx = train_idx + train_idx
        train_idx = train_idx[:64]
        val_idx = val_idx[:16]
        test_idx = test_idx[:16]

    backbone = resolve_backbone_name(train_cfg.get("image_backbone", "efficientnet_b0"))
    in_chans = infer_in_channels(frame.iloc[train_idx[0]]["patch_path"])
    stats_cap = 64 if smoke_test else None
    band_mean, band_std = compute_band_statistics(frame, train_idx, max_samples=stats_cap)

    cache_patches = bool(train_cfg.get("cache_patches", True))
    train_ds = PatchDataset(
        frame,
        train_idx,
        band_mean,
        band_std,
        log1p_target=bool(train_cfg.get("log1p_target", False)),
        transform=SatelliteTrainAugment(),
        cache_patches=cache_patches,
    )
    val_ds = PatchDataset(
        frame,
        val_idx,
        band_mean,
        band_std,
        log1p_target=bool(train_cfg.get("log1p_target", False)),
        transform=NoAugment(),
        cache_patches=cache_patches,
    )
    test_ds = PatchDataset(
        frame,
        test_idx,
        band_mean,
        band_std,
        log1p_target=bool(train_cfg.get("log1p_target", False)),
        transform=NoAugment(),
        cache_patches=cache_patches,
    )

    batch_size = int(train_cfg.get("batch_size", 32))
    if smoke_test:
        batch_size = min(batch_size, 16)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_image_regressor(
        backbone,
        in_chans,
        dropout=float(train_cfg.get("dropout", 0.2)),
    ).to(device)

    lr = float(train_cfg.get("learning_rate_heads", 1e-3))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(train_cfg.get("weight_decay", 1e-4)))
    max_epochs = 1 if smoke_test else int(train_cfg.get("max_epochs", 50))
    warmup_epochs = int(train_cfg.get("warmup_epochs", 3))
    scheduler = cosine_warmup_scheduler(
        optimizer,
        warmup_epochs=warmup_epochs,
        max_epochs=max_epochs,
        steps_per_epoch=max(1, len(train_loader)),
    )
    loss_fn = huber_loss(float(train_cfg.get("huber_delta", 1.0)))
    use_amp = bool(train_cfg.get("use_amp", True)) and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    ckpt_dir = checkpoint_dir(cfg, fold, backbone)
    start_epoch = 0
    if resume:
        latest = latest_checkpoint(ckpt_dir)
        if latest:
            payload = load_checkpoint(latest, model, optimizer, scheduler)
            start_epoch = int(payload.get("epoch", 0))
            band_mean = np.asarray(payload.get("band_mean", band_mean))
            band_std = np.asarray(payload.get("band_std", band_std))

    early = EarlyStopping(patience=int(train_cfg.get("early_stopping_patience", 8)))

    history: list[dict[str, Any]] = []
    for epoch in range(start_epoch, max_epochs):
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            loss_fn,
            device,
            scaler,
            use_amp=use_amp,
            scheduler=scheduler,
        )
        val_metrics = evaluate(
            model,
            val_loader,
            device,
            log1p_target=bool(train_cfg.get("log1p_target", False)),
            use_amp=use_amp,
        )
        row = {"epoch": epoch + 1, "train_loss": train_loss, "val_rmse": val_metrics["rmse"]}
        history.append(row)
        append_epoch_log(run_dir, row)
        improved = early.step(val_metrics["rmse"])

        ckpt_path = ckpt_dir / f"epoch_{epoch + 1:03d}.pt"
        meta = {"fold": fold, "backbone": backbone, "protocol": "leave_station_out"}
        if bool(train_cfg.get("checkpoint_every_epoch", True)):
            save_checkpoint(
                ckpt_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch + 1,
                band_mean=band_mean,
                band_std=band_std,
                meta=meta,
            )
        if improved:
            save_checkpoint(
                ckpt_dir / "best.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch + 1,
                band_mean=band_mean,
                band_std=band_std,
                meta={**meta},
            )
        if early.should_stop and not smoke_test:
            break

    best_path = ckpt_dir / "best.pt"
    if best_path.is_file():
        load_checkpoint(best_path, model, None, None)

    test_metrics = evaluate(
        model,
        test_loader,
        device,
        log1p_target=bool(train_cfg.get("log1p_target", False)),
        use_amp=use_amp,
    )
    save_curves(run_dir)
    result = {
        "fold": fold,
        "backbone": backbone,
        "protocol": "leave_station_out",
        "test": test_metrics,
        "epochs_ran": len(history),
        "checkpoint_dir": str(ckpt_dir),
    }
    save_json(run_dir / f"metrics_fold_{fold}.json", result)
    return result


def run_image_only_training(
    cfg: dict[str, Any],
    *,
    folds: list[int],
    smoke_test: bool,
    resume: bool,
    run_id: str,
) -> list[dict[str, Any]]:
    run_dir = init_run_dir(cfg, run_id)
    results = []
    for fold in folds:
        results.append(
            train_image_fold(cfg, fold=fold, smoke_test=smoke_test, resume=resume, run_dir=run_dir)
        )
    save_json(run_dir / "metrics_all.json", {"runs": results})
    return results