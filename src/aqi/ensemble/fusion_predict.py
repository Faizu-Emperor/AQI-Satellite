"""Load trained fusion checkpoints and predict PM2.5."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from aqi.data.dataset import compute_band_statistics
from aqi.data.fusion_dataset import FusionDataset
from aqi.data.tabular_preprocess import TabularPreprocessor
from aqi.data.transforms import NoAugment
from aqi.models.fusion import FusionModel
from aqi.models.image_branch import infer_in_channels, resolve_backbone_name
from aqi.train.baselines import tabular_feature_columns
from aqi.train.fusion import fusion_checkpoint_dir
from aqi.train.image_only import load_checkpoint


def _collect_predictions(model: FusionModel, loader: DataLoader, device: torch.device, *, log1p: bool) -> np.ndarray:
    model.eval()
    preds: list[float] = []
    use_amp = device.type == "cuda"
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, enabled=use_amp):
                outputs = model(batch["image"], batch["tabular"], training=False)
            pred = outputs["pm25"].detach().cpu().numpy()
            if log1p:
                pred = np.expm1(pred)
            preds.extend(pred.reshape(-1).tolist())
    return np.asarray(preds, dtype=float)


def predict_fusion_seed(
    cfg: dict[str, Any],
    frame: pd.DataFrame,
    *,
    train_idx: list[int],
    predict_idx: list[int],
    fold: int,
    seed: int,
    device: torch.device | None = None,
) -> np.ndarray:
    train_cfg = cfg["training"]
    fusion_cfg = cfg.get("fusion", {})
    feature_cols = tabular_feature_columns(frame)
    tabular = TabularPreprocessor.fit(frame, train_idx, feature_cols)
    band_mean, band_std = compute_band_statistics(frame, train_idx, max_samples=None)
    backbone = resolve_backbone_name(train_cfg.get("image_backbone", "efficientnet_b0"))
    log1p = bool(train_cfg.get("log1p_target", False))

    ds = FusionDataset(
        frame,
        predict_idx,
        band_mean,
        band_std,
        tabular,
        log1p_target=log1p,
        predict_no2=False,
        predict_aqi_category=False,
        transform=NoAugment(),
    )
    batch_size = min(int(train_cfg.get("batch_size", 32)), 64)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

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
        modality_dropout_p=float(fusion_cfg.get("modality_dropout_p", 0.0)),
    )
    ckpt_path = fusion_checkpoint_dir(cfg, "leave_station_out", fold, seed) / "best.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Fusion checkpoint missing: {ckpt_path}")

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    payload = load_checkpoint(ckpt_path, model, None, None)
    if payload.get("band_mean") is not None:
        band_mean = np.asarray(payload["band_mean"], dtype=np.float32)
        band_std = np.asarray(payload["band_std"], dtype=np.float32)

    return _collect_predictions(model, loader, device, log1p=log1p)


def predict_fusion_seeds_stack(
    cfg: dict[str, Any],
    frame: pd.DataFrame,
    *,
    train_idx: list[int],
    predict_idx: list[int],
    fold: int,
    seeds: list[int],
    device: torch.device | None = None,
) -> np.ndarray:
    """Shape (n_samples, n_seeds)."""
    preds = [
        predict_fusion_seed(
            cfg,
            frame,
            train_idx=train_idx,
            predict_idx=predict_idx,
            fold=fold,
            seed=int(s),
            device=device,
        )
        for s in seeds
    ]
    return np.stack(preds, axis=1)


def predict_fusion_seed_mean(
    cfg: dict[str, Any],
    frame: pd.DataFrame,
    *,
    train_idx: list[int],
    predict_idx: list[int],
    fold: int,
    seeds: list[int],
    device: torch.device | None = None,
) -> np.ndarray:
    preds = [
        predict_fusion_seed(
            cfg,
            frame,
            train_idx=train_idx,
            predict_idx=predict_idx,
            fold=fold,
            seed=int(s),
            device=device,
        )
        for s in seeds
    ]
    return np.mean(np.stack(preds, axis=0), axis=0)