"""Train/eval loops for ablation models."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from aqi.eval.metrics import regression_metrics
from aqi.models.ablation import TabularRegressor
from aqi.models.fusion import FusionModel


def _forward(model: nn.Module, batch: dict[str, torch.Tensor], *, training: bool) -> torch.Tensor:
    if isinstance(model, FusionModel):
        return model(batch["image"], batch["tabular"], training=training)["pm25"]
    if isinstance(model, TabularRegressor):
        return model(batch["tabular"])["pm25"]
    out = model(batch["image"])
    if isinstance(out, dict):
        return out["pm25"]
    return out


def train_ablation_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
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
            pred = _forward(model, batch, training=True)
            loss = loss_fn(pred, batch["pm25"])
        if scaler and use_amp and device.type == "cuda":
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        if scheduler is not None:
            scheduler.step()
        bs = batch["pm25"].size(0)
        total += float(loss.item()) * bs
        n += bs
    return total / max(n, 1)


@torch.no_grad()
def eval_ablation_pm25(
    model: nn.Module,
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
            pred = _forward(model, batch, training=False).detach().cpu().numpy()
        tgt = batch["pm25"].detach().cpu().numpy()
        if log1p_target:
            pred = np.expm1(pred)
            tgt = np.expm1(tgt)
        preds.extend(pred.reshape(-1).tolist())
        targets.extend(tgt.reshape(-1).tolist())
    return regression_metrics(np.asarray(targets), np.asarray(preds))