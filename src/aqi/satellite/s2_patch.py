"""Patch array helpers (no Earth Engine dependency)."""

from __future__ import annotations

from typing import Any

import numpy as np

DEFAULT_PATCH_CRS = "EPSG:32643"


def sample_rectangle_band_dict(payload: dict[str, Any] | None) -> dict[str, Any]:
    """Band arrays from EE sampleRectangle GeoJSON Feature or flat legacy payload."""
    if not payload:
        return {}
    if isinstance(payload.get("properties"), dict):
        return payload["properties"]
    return payload


def fit_patch_2d(
    arr: np.ndarray,
    patch_size: int,
    *,
    band: str = "",
    max_adjust_px: int = 2,
) -> np.ndarray:
    """Crop or pad to (patch_size, patch_size); fail if farther than max_adjust_px off."""
    data = np.asarray(arr, dtype=np.float32)
    if data.ndim != 2:
        raise ValueError(f"Band {band or '?'} expected 2-D array, got shape {data.shape}")
    h, w = data.shape
    if abs(h - patch_size) > max_adjust_px or abs(w - patch_size) > max_adjust_px:
        raise ValueError(
            f"Band {band or '?'} shape {data.shape} not within {max_adjust_px}px of "
            f"({patch_size}, {patch_size})"
        )
    if h > patch_size:
        y0 = (h - patch_size) // 2
        data = data[y0 : y0 + patch_size, :]
    if w > patch_size:
        x0 = (w - patch_size) // 2
        data = data[:, x0 : x0 + patch_size]
    h, w = data.shape
    if h == patch_size and w == patch_size:
        return data
    out = np.zeros((patch_size, patch_size), dtype=np.float32)
    y0 = (patch_size - h) // 2
    x0 = (patch_size - w) // 2
    out[y0 : y0 + h, x0 : x0 + w] = data
    return out