"""Generic train/val loops with AMP."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from aqi.eval.metrics import regression_metrics


def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    log1p_target: bool,
    use_amp: bool,
) -> dict[str, Any]:
    model.eval()
    preds: list[float] = []
    targets: list[float] = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            with torch.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda"):
                out = model(x)
            pred = out.detach().cpu().numpy()
            tgt = y.detach().cpu().numpy()
            if log1p_target:
                pred = np.expm1(pred)
                tgt = np.expm1(tgt)
            preds.extend(pred.reshape(-1).tolist())
            targets.extend(tgt.reshape(-1).tolist())
    return regression_metrics(np.asarray(targets), np.asarray(preds))


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: torch.nn.Module,
    device: torch.device,
    scaler: torch.cuda.amp.GradScaler | None,
    *,
    use_amp: bool,
    scheduler: torch.optim.lr_scheduler._LRScheduler | None = None,
) -> float:
    model.train()
    total = 0.0
    n = 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device).squeeze(-1)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda"):
            pred = model(x)
            loss = loss_fn(pred, y)
        if scaler and use_amp and device.type == "cuda":
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        if scheduler is not None:
            scheduler.step()
        bs = x.size(0)
        total += float(loss.item()) * bs
        n += bs
    return total / max(n, 1)


def cosine_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    warmup_epochs: int,
    max_epochs: int,
    steps_per_epoch: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    total_steps = max(1, max_epochs * steps_per_epoch)
    warmup_steps = max(1, warmup_epochs * steps_per_epoch)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)