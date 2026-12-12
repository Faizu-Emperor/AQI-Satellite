"""Patch file I/O."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def load_patch_npy(path: str | Path) -> np.ndarray:
    """Load (C, H, W) float32 patch saved by Stage 2 export."""
    return np.load(path)