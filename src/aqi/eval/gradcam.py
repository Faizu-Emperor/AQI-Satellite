"""Grad-CAM overlays for fusion image branch."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from aqi.models.fusion import FusionModel


class _FusionImageTarget(nn.Module):
    """Grad-CAM wrapper: image in -> PM2.5 scalar out (tabular fixed)."""

    def __init__(self, fusion: FusionModel, tabular: torch.Tensor) -> None:
        super().__init__()
        self.fusion = fusion
        self.register_buffer("tabular", tabular)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        out = self.fusion(image, self.tabular.expand(image.size(0), -1), training=False)
        return out["pm25"].unsqueeze(-1)


def _target_layer(model: FusionModel) -> list[nn.Module]:
    bb = model.image_backbone
    if hasattr(bb, "blocks") and len(bb.blocks) > 0:
        return [bb.blocks[-1]]
    if hasattr(bb, "layer4"):
        return [bb.layer4[-1]]
    # Last conv2d in backbone
    convs = [m for m in bb.modules() if isinstance(m, nn.Conv2d)]
    if convs:
        return [convs[-1]]
    raise RuntimeError("Could not resolve Grad-CAM target layer for backbone")


def save_gradcam_samples(
    model: FusionModel,
    samples: list[tuple[torch.Tensor, torch.Tensor, str]],
    out_dir: Path,
    device: torch.device,
) -> list[Path]:
    try:
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    except ImportError as exc:
        raise ImportError("Install grad-cam (see requirements-colab.txt) for Grad-CAM plots") from exc

    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    written: list[Path] = []
    targets = [ClassifierOutputTarget(0)]

    for idx, (image, tabular, tag) in enumerate(samples):
        image = image.unsqueeze(0).to(device)
        tabular = tabular.unsqueeze(0).to(device)
        wrapper = _FusionImageTarget(model, tabular[0]).to(device)
        cam = GradCAM(model=wrapper, target_layers=_target_layer(wrapper.fusion))
        grayscale = cam(input_tensor=image, targets=targets)[0]
        rgb = image[0, :3].detach().cpu().numpy()
        rgb = np.transpose(rgb, (1, 2, 0))
        rgb = (rgb - rgb.min()) / max(float(rgb.max() - rgb.min()), 1e-6)

        fig, axes = plt.subplots(1, 2, figsize=(8, 4))
        axes[0].imshow(np.clip(rgb, 0, 1))
        axes[0].set_title("RGB (first 3 bands)")
        axes[0].axis("off")
        axes[1].imshow(rgb)
        axes[1].imshow(grayscale, cmap="jet", alpha=0.45)
        axes[1].set_title("Grad-CAM")
        axes[1].axis("off")
        fig.suptitle(tag)
        path = out_dir / f"gradcam_{idx:02d}_{tag.replace('/', '_')}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        written.append(path)
    return written