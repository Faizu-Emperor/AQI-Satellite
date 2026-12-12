"""Multimodal fusion model."""

from __future__ import annotations

import random

import torch
import torch.nn as nn
import timm

from aqi.models.tabular_branch import TabularMLP


class FusionModel(nn.Module):
    def __init__(
        self,
        *,
        backbone_name: str,
        in_chans: int,
        tabular_dim: int,
        image_embed_dim: int = 256,
        tabular_hidden: int = 128,
        tabular_embed_dim: int = 128,
        fusion_hidden: int = 64,
        dropout: float = 0.2,
        predict_no2: bool = False,
        predict_aqi_category: bool = False,
        modality_dropout_p: float = 0.0,
        n_aqi_classes: int = 6,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.predict_no2 = predict_no2
        self.predict_aqi_category = predict_aqi_category
        self.modality_dropout_p = modality_dropout_p

        self.image_backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            in_chans=in_chans,
            num_classes=0,
            global_pool="avg",
        )
        self.image_proj = nn.Linear(self.image_backbone.num_features, image_embed_dim)
        self.tabular_mlp = TabularMLP(
            tabular_dim,
            hidden=tabular_hidden,
            out_dim=tabular_embed_dim,
            dropout=dropout,
        )
        trunk_in = image_embed_dim + tabular_embed_dim
        self.fusion_trunk = nn.Sequential(
            nn.Linear(trunk_in, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(256, fusion_hidden),
            nn.ReLU(inplace=True),
        )
        self.pm25_head = nn.Linear(fusion_hidden, 1)
        self.no2_head = nn.Linear(fusion_hidden, 1) if predict_no2 else None
        self.aqi_head = nn.Linear(fusion_hidden, n_aqi_classes) if predict_aqi_category else None

    def forward(self, image: torch.Tensor, tabular: torch.Tensor, *, training: bool = False) -> dict[str, torch.Tensor]:
        img_e = self.image_proj(self.image_backbone(image))
        tab_e = self.tabular_mlp(tabular)

        if training and self.modality_dropout_p > 0:
            if random.random() < self.modality_dropout_p:
                img_e = torch.zeros_like(img_e)
            if random.random() < self.modality_dropout_p:
                tab_e = torch.zeros_like(tab_e)

        fused = torch.cat([img_e, tab_e], dim=1)
        h = self.fusion_trunk(fused)
        outputs: dict[str, torch.Tensor] = {"pm25": self.pm25_head(h).squeeze(-1)}
        if self.no2_head is not None:
            outputs["no2"] = self.no2_head(h).squeeze(-1)
        if self.aqi_head is not None:
            outputs["aqi_logits"] = self.aqi_head(h)
        return outputs

    def backbone_parameters(self):
        return self.image_backbone.parameters()

    def head_parameters(self):
        for name, param in self.named_parameters():
            if not name.startswith("image_backbone."):
                yield param