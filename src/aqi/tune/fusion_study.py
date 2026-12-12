"""Optuna tuning for fusion CNN (short epochs + MedianPruner)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import optuna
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
from aqi.train.fusion import _build_optimizer, _repeat_to_at_least, _set_backbone_trainable
from aqi.train.fusion_loop import evaluate_pm25, train_one_epoch
from aqi.train.losses import huber_loss
from aqi.train.loop import cosine_warmup_scheduler
from aqi.tune.storage import sqlite_url


def _augment_from_strength(strength: float) -> SatelliteTrainAugment:
    return SatelliteTrainAugment(noise_std=0.01 + 0.04 * strength, max_shift_frac=0.02 + 0.06 * strength)


def run_fusion_study(cfg: dict[str, Any], *, smoke_test: bool, resume: bool) -> optuna.Study:
    optuna_cfg = cfg.get("optuna", {})
    train_cfg = cfg["training"]
    fusion_cfg = cfg.get("fusion", {})
    n_trials = 3 if smoke_test else int(optuna_cfg.get("fusion_n_trials", 25))
    max_epochs = 2 if smoke_test else int(optuna_cfg.get("fusion_short_epochs", 5))
    tune_fold = int(optuna_cfg.get("fusion_tune_fold", 0))
    backbones = list(optuna_cfg.get("backbone_choices", ["efficientnet_b0", "resnet18"]))

    frame = load_dataset_indexed(cfg)
    split = load_split_payload(Path(cfg["paths"]["splits_dir"]), "leave_station_out", tune_fold)
    train_idx = list(split["train_idx"])
    val_idx = list(split["val_idx"])
    if smoke_test:
        train_idx = _repeat_to_at_least(train_idx, 64)
        val_idx = val_idx[:16]

    feature_cols = tabular_feature_columns(frame)
    log1p = bool(train_cfg.get("log1p_target", False))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=int(optuna_cfg.get("fusion_pruner_startup", 5)),
        n_warmup_steps=int(optuna_cfg.get("fusion_pruner_warmup_epochs", 1)),
    )
    storage = sqlite_url(cfg, "fusion.db")
    study_name = optuna_cfg.get("fusion_study_name", "fusion_hparams")

    def objective(trial: optuna.Trial) -> float:
        backbone_raw = trial.suggest_categorical("image_backbone", backbones)
        backbone = resolve_backbone_name(backbone_raw)
        params = {
            "learning_rate_heads": trial.suggest_float("learning_rate_heads", 1e-4, 3e-3, log=True),
            "learning_rate_backbone": trial.suggest_float("learning_rate_backbone", 1e-5, 3e-4, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
            "dropout": trial.suggest_float("dropout", 0.05, 0.45),
            "image_embed_dim": trial.suggest_categorical("image_embed_dim", [128, 192, 256, 384]),
            "tabular_embed_dim": trial.suggest_categorical("tabular_embed_dim", [64, 128, 192]),
            "fusion_hidden": trial.suggest_categorical("fusion_hidden", [32, 64, 128]),
            "huber_delta": trial.suggest_float("huber_delta", 0.5, 2.0),
            "augment_strength": trial.suggest_float("augment_strength", 0.0, 1.0),
            "patch_size_note": trial.suggest_categorical("patch_size_px", [128, 224]),
        }

        tabular = TabularPreprocessor.fit(frame, train_idx, feature_cols)
        band_mean, band_std = compute_band_statistics(frame, train_idx, max_samples=64 if smoke_test else None)
        in_chans = infer_in_channels(frame.iloc[train_idx[0]]["patch_path"])

        train_ds = FusionDataset(
            frame,
            train_idx,
            band_mean,
            band_std,
            tabular,
            log1p_target=log1p,
            predict_no2=False,
            predict_aqi_category=False,
            transform=_augment_from_strength(params["augment_strength"]),
        )
        val_ds = FusionDataset(
            frame,
            val_idx,
            band_mean,
            band_std,
            tabular,
            log1p_target=log1p,
            predict_no2=False,
            predict_aqi_category=False,
            transform=NoAugment(),
        )
        batch_size = min(int(train_cfg.get("batch_size", 32)), 16 if smoke_test else 10_000)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

        model = FusionModel(
            backbone_name=backbone,
            in_chans=in_chans,
            tabular_dim=len(feature_cols),
            image_embed_dim=int(params["image_embed_dim"]),
            tabular_hidden=int(fusion_cfg.get("tabular_hidden", 128)),
            tabular_embed_dim=int(params["tabular_embed_dim"]),
            fusion_hidden=int(params["fusion_hidden"]),
            dropout=float(params["dropout"]),
            predict_no2=False,
            predict_aqi_category=False,
            modality_dropout_p=float(fusion_cfg.get("modality_dropout_p", 0.1)),
        ).to(device)

        _set_backbone_trainable(model, False)
        optimizer = _build_optimizer(
            model,
            lr_heads=float(params["learning_rate_heads"]),
            lr_backbone=float(params["learning_rate_backbone"]),
            weight_decay=float(params["weight_decay"]),
            train_backbone=False,
        )
        scheduler = cosine_warmup_scheduler(
            optimizer,
            warmup_epochs=0,
            max_epochs=max_epochs,
            steps_per_epoch=max(1, len(train_loader)),
        )
        huber = huber_loss(float(params["huber_delta"]))
        use_amp = bool(train_cfg.get("use_amp", True)) and device.type == "cuda"
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
        trial_fusion_cfg = dict(fusion_cfg)
        trial_fusion_cfg["predict_no2"] = False
        trial_fusion_cfg["predict_aqi_category"] = False

        last_val = float("inf")
        for epoch in range(max_epochs):
            train_one_epoch(
                model,
                train_loader,
                optimizer,
                huber,
                trial_fusion_cfg,
                device,
                scaler,
                use_amp=use_amp,
                scheduler=scheduler,
            )
            val_metrics = evaluate_pm25(model, val_loader, device, log1p_target=log1p, use_amp=use_amp)
            last_val = float(val_metrics["rmse"])
            trial.report(last_val, step=epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return last_val

    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        load_if_exists=resume,
        direction="minimize",
        pruner=pruner,
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=not smoke_test)
    return study