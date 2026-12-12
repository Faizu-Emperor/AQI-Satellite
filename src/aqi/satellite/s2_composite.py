"""Sentinel-2 composites and patch extraction."""

from __future__ import annotations

from typing import Any

import ee
import numpy as np


def mask_s2_sr(image: ee.Image) -> ee.Image:
    """Cloud/shadow/cirrus mask using QA60 + SCL (harmonized L2A)."""
    qa = image.select("QA60")
    cloud_bit = 1 << 10
    cirrus_bit = 1 << 11
    qa_ok = qa.bitwiseAnd(cloud_bit).eq(0).And(qa.bitwiseAnd(cirrus_bit).eq(0))
    scl = image.select("SCL")
    scl_ok = (
        scl.neq(0)
        .And(scl.neq(1))
        .And(scl.neq(3))
        .And(scl.neq(8))
        .And(scl.neq(9))
        .And(scl.neq(10))
        .And(scl.neq(11))
    )
    return image.updateMask(qa_ok.And(scl_ok))


def s2_cloud_fraction(collection: ee.ImageCollection) -> ee.Image:
    """Per-pixel fraction of cloudy observations in the collection (0–1)."""
    def _cloud_flag(img: ee.Image) -> ee.Image:
        scl = img.select("SCL")
        cloudy = scl.eq(3).Or(scl.eq(8)).Or(scl.eq(9)).Or(scl.eq(10)).Or(scl.eq(11)).rename("cloud")
        return cloudy

    return collection.map(_cloud_flag).mean().rename("cloud_fraction")


def build_s2_composite(
    collection_id: str,
    point: ee.Geometry,
    date_from: str,
    date_to: str,
    bands: list[str],
) -> tuple[ee.Image, ee.ImageCollection, ee.Image]:
    collection = (
        ee.ImageCollection(collection_id)
        .filterBounds(point)
        .filterDate(date_from, date_to)
        .select(bands + ["SCL", "QA60"])
    )
    cloud_frac_img = s2_cloud_fraction(collection.select("SCL"))
    masked = collection.map(mask_s2_sr)
    composite = masked.select(bands).median()
    return composite, collection, cloud_frac_img


def patch_region(point: ee.Geometry, patch_size_px: int, scale_m: float) -> ee.Geometry:
    radius_m = patch_size_px * scale_m / 2.0
    return point.buffer(radius_m).bounds()


def sample_patch_array(
    image: ee.Image,
    region: ee.Geometry,
    bands: list[str],
    *,
    max_retries: int = 5,
) -> dict[str, Any]:
    """Pull a patch via sampleRectangle with retries on EE quota errors."""
    import time

    last_err: Exception | None = None
    sample = image.select(bands).sampleRectangle(region=region, defaultValue=0)
    for attempt in range(max_retries):
        try:
            payload = sample.getInfo()
            if not payload:
                return {"arrays": {}, "valid_fraction": 0.0}
            arrays: dict[str, np.ndarray] = {}
            for band in bands:
                if band not in payload:
                    continue
                arrays[band] = np.asarray(payload[band], dtype=np.float32)
            if not arrays:
                return {"arrays": {}, "valid_fraction": 0.0}
            ref = next(iter(arrays.values()))
            mask = ref > 0
            valid_fraction = float(mask.mean()) if ref.size else 0.0
            return {"arrays": arrays, "valid_fraction": valid_fraction}
        except ee.EEException as exc:
            last_err = exc
            msg = str(exc).lower()
            if "quota" in msg or "rate" in msg or "too many" in msg:
                time.sleep(2 ** attempt)
                continue
            raise
    raise RuntimeError(f"EE sampleRectangle failed after retries: {last_err}")


def stack_bands(arrays: dict[str, np.ndarray], band_order: list[str]) -> np.ndarray:
    planes = [arrays[b] for b in band_order if b in arrays]
    if not planes:
        raise ValueError("No bands in patch sample")
    return np.stack(planes, axis=0)