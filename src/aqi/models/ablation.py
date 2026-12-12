"""Ablation models (tabular-only / image / fusion subsets)."""

from __future__ import annotations

import torch.nn as nn

from aqi.models.fusion import FusionModel
from aqi.models.image_branch import create_image_regressor
from aqi.models.tabular_branch import TabularMLP


class TabularRegressor(nn.Module):
    def __init__(self, tabular_dim: int, hidden: int = 128, dropout: float = 0.2) -> None:
        super().__init__()
        self.mlp = TabularMLP(tabular_dim, hidden=hidden, out_dim=hidden, dropout=dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, tabular: nn.Tensor) -> dict[str, nn.Tensor]:
        h = self.mlp(tabular)
        return {"pm25": self.head(h).squeeze(-1)}


def build_ablation_model(
    *,
    spec: dict,
    fusion_cfg: dict,
    train_cfg: dict,
    backbone: str,
    in_chans: int,
    tabular_dim: int,
) -> nn.Module:
    use_image = bool(spec.get("use_image", False))
    model_type = spec.get("model", "neural")
    if model_type == "xgboost":
        raise ValueError("XGBoost ablations use sklearn path, not torch module.")

    if use_image and tabular_dim > 0:
        return FusionModel(
            backbone_name=backbone,
            in_chans=in_chans,
            tabular_dim=tabular_dim,
            image_embed_dim=int(fusion_cfg.get("image_embed_dim", 256)),
            tabular_hidden=int(fusion_cfg.get("tabular_hidden", 128)),
            tabular_embed_dim=int(fusion_cfg.get("tabular_embed_dim", 128)),
            fusion_hidden=int(fusion_cfg.get("fusion_hidden", 64)),
            dropout=float(train_cfg.get("dropout", 0.2)),
            predict_no2=False,
            predict_aqi_category=False,
            modality_dropout_p=0.0,
        )
    if use_image:
        return create_image_regressor(
            backbone,
            in_chans,
            dropout=float(train_cfg.get("dropout", 0.2)),
        )
    return TabularRegressor(tabular_dim, hidden=int(fusion_cfg.get("tabular_hidden", 128)), dropout=float(train_cfg.get("dropout", 0.2)))