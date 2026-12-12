"""PyTorch datasets for patch tensors."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from aqi.data.patch_cache import load_patch_cached
from aqi.data.patches import load_patch_npy


def compute_band_statistics(
    frame: pd.DataFrame,
    indices: list[int],
    *,
    max_samples: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean/std from train split only."""
    use_idx = indices if max_samples is None else indices[:max_samples]
    sums = None
    sq_sums = None
    count = 0
    for i in use_idx:
        patch = load_patch_npy(frame.iloc[i]["patch_path"])
        if sums is None:
            c = patch.shape[0]
            sums = np.zeros(c, dtype=np.float64)
            sq_sums = np.zeros(c, dtype=np.float64)
        flat = patch.reshape(patch.shape[0], -1)
        sums += flat.sum(axis=1)
        sq_sums += (flat ** 2).sum(axis=1)
        count += flat.shape[1]
    if count == 0 or sums is None:
        raise ValueError("No patches available to compute band statistics.")
    mean = sums / count
    var = np.maximum(sq_sums / count - mean ** 2, 1e-8)
    std = np.sqrt(var)
    std = np.where(std < 1e-6, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


class PatchDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        indices: list[int],
        band_mean: np.ndarray,
        band_std: np.ndarray,
        target_col: str = "pm25",
        log1p_target: bool = False,
        transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
        cache_patches: bool = True,
    ) -> None:
        self.frame = frame.iloc[indices].reset_index(drop=True)
        self.band_mean = band_mean
        self.band_std = band_std
        self.target_col = target_col
        self.log1p_target = log1p_target
        self.transform = transform
        self.cache_patches = cache_patches
        self._patch_cache: dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.frame.iloc[idx]
        path = Path(row["patch_path"])
        patch = load_patch_cached(path, self._patch_cache, enabled=self.cache_patches).astype(np.float32)
        patch = (patch - self.band_mean[:, None, None]) / self.band_std[:, None, None]
        x = torch.from_numpy(patch)
        if self.transform:
            x = self.transform(x)
        y_val = float(row[self.target_col])
        if self.log1p_target:
            y_val = float(np.log1p(max(y_val, 0.0)))
        y = torch.tensor([y_val], dtype=torch.float32)
        return x, y