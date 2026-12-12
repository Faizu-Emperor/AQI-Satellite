"""Multimodal patch + tabular dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from aqi.aqi_utils import CATEGORY_ORDER, pm25_to_category
from aqi.data.patch_cache import load_patch_cached
from aqi.data.tabular_preprocess import TabularPreprocessor


class FusionDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        indices: list[int],
        band_mean: np.ndarray,
        band_std: np.ndarray,
        tabular: TabularPreprocessor,
        *,
        log1p_target: bool,
        predict_no2: bool,
        predict_aqi_category: bool,
        transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
        cache_patches: bool = True,
    ) -> None:
        self.frame = frame.iloc[indices].reset_index(drop=True)
        self.band_mean = band_mean
        self.band_std = band_std
        self.tabular = tabular
        self.tab_matrix = tabular.transform(frame, indices)
        self.log1p_target = log1p_target
        self.predict_no2 = predict_no2
        self.predict_aqi_category = predict_aqi_category
        self.transform = transform
        self.cache_patches = cache_patches
        self._patch_cache: dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.frame)

    def _target_pm25(self, val: float) -> float:
        if self.log1p_target:
            return float(np.log1p(max(val, 0.0)))
        return float(val)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.frame.iloc[idx]
        patch = load_patch_cached(
            Path(row["patch_path"]), self._patch_cache, enabled=self.cache_patches
        ).astype(np.float32)
        patch = (patch - self.band_mean[:, None, None]) / self.band_std[:, None, None]
        img = torch.from_numpy(patch)
        if self.transform:
            img = self.transform(img)
        tab = torch.from_numpy(self.tab_matrix[idx])

        y_pm25 = torch.tensor(self._target_pm25(float(row["pm25"])), dtype=torch.float32)
        sample: dict[str, torch.Tensor] = {"image": img, "tabular": tab, "pm25": y_pm25}

        if self.predict_no2:
            no2 = row.get("no2")
            if pd.isna(no2):
                sample["no2"] = torch.tensor(0.0, dtype=torch.float32)
                sample["no2_mask"] = torch.tensor(0.0, dtype=torch.float32)
            else:
                val = float(no2)
                if self.log1p_target:
                    val = float(np.log1p(max(val, 0.0)))
                sample["no2"] = torch.tensor(val, dtype=torch.float32)
                sample["no2_mask"] = torch.tensor(1.0, dtype=torch.float32)

        if self.predict_aqi_category:
            cls = CATEGORY_ORDER.index(pm25_to_category(max(0.0, float(row["pm25"]))))
            sample["aqi_class"] = torch.tensor(cls, dtype=torch.long)

        return sample