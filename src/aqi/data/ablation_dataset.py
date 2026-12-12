"""Dataset for ablation runs (optional image and tabular columns)."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from aqi.data.patch_cache import load_patch_cached
from aqi.data.tabular_preprocess import TabularPreprocessor


class AblationDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        indices: list[int],
        *,
        use_image: bool,
        band_mean: np.ndarray | None,
        band_std: np.ndarray | None,
        tabular: TabularPreprocessor | None,
        log1p_target: bool,
        transform: Callable | None = None,
        cache_patches: bool = True,
    ) -> None:
        self.frame = frame.iloc[indices].reset_index(drop=True)
        self.use_image = use_image
        self.band_mean = band_mean
        self.band_std = band_std
        self.tabular = tabular
        self.tab_matrix = tabular.transform(frame, indices) if tabular else None
        self.log1p_target = log1p_target
        self.transform = transform
        self.cache_patches = cache_patches
        self._patch_cache: dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.frame.iloc[idx]
        sample: dict[str, torch.Tensor] = {}
        if self.use_image:
            assert self.band_mean is not None and self.band_std is not None
            patch = load_patch_cached(
                Path(row["patch_path"]), self._patch_cache, enabled=self.cache_patches
            ).astype(np.float32)
            patch = (patch - self.band_mean[:, None, None]) / self.band_std[:, None, None]
            img = torch.from_numpy(patch)
            if self.transform:
                img = self.transform(img)
            sample["image"] = img
        if self.tab_matrix is not None:
            sample["tabular"] = torch.from_numpy(self.tab_matrix[idx])
        y = float(row["pm25"])
        if self.log1p_target:
            y = float(np.log1p(max(y, 0.0)))
        sample["pm25"] = torch.tensor(y, dtype=torch.float32)
        return sample