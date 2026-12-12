"""Fusion train/eval loops."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from aqi.eval.metrics import regression_metrics
from aqi.models.fusion import FusionModel


def _loss_batch(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    *,
    huber: nn.Module,
    fusion_cfg: dict[str, Any],
) -> torch.Tensor:
    loss = huber(outputs["pm25"], batch["pm25"])
    if fusion_cfg.get("predict_no2", False):
        w = float(fusion_cfg.get("no2_loss_weight", 0.3))
        mask = batch["no2_mask"]
        no2_loss = huber(outputs["no2"], batch["no2"])
        denom = torch.clamp(mask.sum(), min=1.0)
        loss = loss + w * (no2_loss * mask).sum() / denom
    if fusion_cfg.get("predict_aqi_category", False):
        w = float(fusion_cfg.get("aqi_loss_weight", 0.2))
        ce = nn.CrossEntropyLoss()
        loss = loss + w * ce(outputs["aqi_logits"], batch["aqi_class"])
    return loss


def train_one_epoch(
    model: FusionModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    huber: nn.Module,
    fusion_cfg: dict[str, Any],
    device: torch.device,
    scaler: torch.cuda.amp.GradScaler | None,
    *,
    use_amp: bool,
    scheduler: torch.optim.lr_scheduler._LRScheduler | None = None,
) -> float:
    model.train()
    total = 0.0
    n = 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda"):
            outputs = model(batch["image"], batch["tabular"], training=True)
            loss = _loss_batch(outputs, batch, huber=huber, fusion_cfg=fusion_cfg)
        if scaler and use_amp and device.type == "cuda":
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        if scheduler is not None:
            scheduler.step()
        bs = batch["image"].size(0)
        total += float(loss.item()) * bs
        n += bs
    return total / max(n, 1)


@torch.no_grad()
def evaluate_pm25(
    model: FusionModel,
    loader: DataLoader,
    device: torch.device,
    *,
    log1p_target: bool,
    use_amp: bool,
) -> dict[str, float]:
    model.eval()
    preds: list[float] = []
    targets: list[float] = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda"):
            outputs = model(batch["image"], batch["tabular"], training=False)
        pred = outputs["pm25"].detach().cpu().numpy()
        tgt = batch["pm25"].detach().cpu().numpy()
        if log1p_target:
            pred = np.expm1(pred)
            tgt = np.expm1(tgt)
        preds.extend(pred.reshape(-1).tolist())
        targets.extend(tgt.reshape(-1).tolist())
    return regression_metrics(np.asarray(targets), np.asarray(preds))