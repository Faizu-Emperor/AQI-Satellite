"""Image CNN backbone + regression head."""

from __future__ import annotations

import torch
import torch.nn as nn
import timm


def create_image_regressor(
    backbone_name: str,
    in_chans: int,
    *,
    pretrained: bool = True,
    dropout: float = 0.2,
) -> nn.Module:
    """
    timm backbone (global pool) -> dropout -> linear(1).

    Uses timm `in_chans` to adapt the first convolution when channels != 3.
    """
    model = timm.create_model(
        backbone_name,
        pretrained=pretrained,
        in_chans=in_chans,
        num_classes=0,
        global_pool="avg",
    )
    feat_dim = model.num_features
    head = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(feat_dim, 1))

    class ImageRegressor(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = model
            self.head = head

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            feats = self.backbone(x)
            return self.head(feats).squeeze(-1)

    return ImageRegressor()


def resolve_backbone_name(name: str) -> str:
    aliases = {
        "efficientnet_b0": "efficientnet_b0",
        "resnet18": "resnet18",
    }
    key = name.lower().replace("-", "_")
    if key not in aliases:
        raise ValueError(f"Unknown backbone {name!r}; choose from {list(aliases)}")
    return aliases[key]


def infer_in_channels(sample_path: str) -> int:
    import numpy as np

    arr = np.load(sample_path)
    return int(arr.shape[0])