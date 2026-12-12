"""In-memory patch .npy cache for training datasets."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from aqi.data.patches import load_patch_npy


def load_patch_cached(
    path: Path | str,
    cache: dict[str, np.ndarray],
    *,
    enabled: bool,
) -> np.ndarray:
    key = str(path)
    if enabled:
        if key not in cache:
            cache[key] = load_patch_npy(Path(path))
        return cache[key]
    return load_patch_npy(Path(path))