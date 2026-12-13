"""Sentinel-2 composites and patch extraction."""

from __future__ import annotations

from typing import Any

import ee
import numpy as np

from aqi.satellite.s2_bands import resolve_s2_select_bands
from aqi.satellite.s2_patch import DEFAULT_PATCH_CRS, fit_patch_2d, sample_rectangle_band_dict


def _scl_clear_mask(scl: ee.Image) -> ee.Image:
    return (
        scl.neq(0)
        .And(scl.neq(1))
        .And(scl.neq(3))
        .And(scl.neq(8))
        .And(scl.neq(9))
        .And(scl.neq(10))
        .And(scl.neq(11))
    )


def mask_s2_sr(image: ee.Image) -> ee.Image:
    """Cloud mask: QA60+cirrus when QA60 exists; otherwise SCL-only (recent L2A)."""
    scl = image.select("SCL")
    scl_ok = _scl_clear_mask(scl)
    has_qa60 = image.bandNames().contains("QA60")
    qa = image.select("QA60")
    cloud_bit = 1 << 10
    cirrus_bit = 1 << 11
    qa_ok = qa.bitwiseAnd(cloud_bit).eq(0).And(qa.bitwiseAnd(cirrus_bit).eq(0))
    mask_with_qa = image.updateMask(qa_ok.And(scl_ok))
    mask_scl_only = image.updateMask(scl_ok)
    return ee.Image(ee.Algorithms.If(has_qa60, mask_with_qa, mask_scl_only))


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
    base = (
        ee.ImageCollection(collection_id)
        .filterBounds(point)
        .filterDate(date_from, date_to)
    )
    n_scenes = int(base.size().getInfo())
    if n_scenes == 0:
        raise RuntimeError(
            f"No Sentinel-2 scenes in composite window [{date_from}, {date_to}) "
            f"(collection={collection_id}; adjust dates or window)"
        )
    first_band_names = base.first().bandNames().getInfo()
    select_bands = resolve_s2_select_bands(bands, first_band_names)
    collection = base.select(select_bands)
    cloud_frac_img = s2_cloud_fraction(collection.select("SCL"))
    masked = collection.map(mask_s2_sr)
    composite = masked.select(bands).median()
    return composite, collection, cloud_frac_img


def build_s2_composite_with_window_fallback(
    collection_id: str,
    point: ee.Geometry,
    day,
    window_days: int,
    bands: list[str],
    *,
    fallback_extra_days: int = 0,
) -> tuple[ee.Image, ee.ImageCollection, ee.Image, tuple[str, str]]:
    """Try composite window; optionally widen once when no scenes (no fabricated data)."""
    from aqi.satellite.dates import date_window

    d_from, d_to = date_window(day, window_days)
    try:
        comp, col, cf = build_s2_composite(collection_id, point, d_from, d_to, bands)
        return comp, col, cf, (d_from, d_to)
    except RuntimeError as exc:
        if fallback_extra_days <= 0 or "No Sentinel-2 scenes" not in str(exc):
            raise
        wide = window_days + fallback_extra_days
        d_from, d_to = date_window(day, wide)
        comp, col, cf = build_s2_composite(collection_id, point, d_from, d_to, bands)
        return comp, col, cf, (d_from, d_to)


def patch_region(
    point: ee.Geometry,
    patch_size_px: int,
    scale_m: float,
    crs: str = DEFAULT_PATCH_CRS,
) -> ee.Geometry:
    """Square patch bounds in projected CRS (meters), sized for patch_size_px at scale_m."""
    half_extent_m = patch_size_px * scale_m / 2.0
    pt_proj = point.transform(crs, 1.0)
    return pt_proj.buffer(half_extent_m).bounds()


def reproject_for_patch(image: ee.Image, scale_m: float, crs: str = DEFAULT_PATCH_CRS) -> ee.Image:
    return image.reproject(crs=crs, scale=scale_m)


def reduce_region_mean(
    image: ee.Image,
    geometry: ee.Geometry,
    band: str,
    *,
    scale: float,
    max_pixels: int = int(1e9),
) -> float | None:
    """Client-side mean reduce; returns None when EE has no valid pixels."""
    stats = image.select(band).reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=geometry,
        scale=scale,
        maxPixels=max_pixels,
    ).getInfo()
    if not stats or band not in stats or stats[band] is None:
        return None
    return float(stats[band])


def sample_patch_array(
    image: ee.Image,
    region: ee.Geometry,
    bands: list[str],
    *,
    patch_size_px: int,
    max_retries: int = 5,
) -> dict[str, Any]:
    """Pull a reprojected patch via sampleRectangle with retries on EE quota errors."""
    import time

    last_err: Exception | None = None
    sample = image.select(bands).sampleRectangle(region=region, defaultValue=0)
    for attempt in range(max_retries):
        try:
            payload = sample.getInfo()
            props = sample_rectangle_band_dict(payload)
            if not props:
                return {"arrays": {}, "valid_fraction": 0.0}
            arrays: dict[str, np.ndarray] = {}
            for band in bands:
                if band not in props:
                    continue
                raw = np.asarray(props[band], dtype=np.float32)
                arrays[band] = fit_patch_2d(raw, patch_size_px, band=band)
            if not arrays:
                keys = sorted(props.keys())
                raise ValueError(
                    f"No bands in patch sample (expected {bands}, got properties keys={keys})"
                )
            ref = next(iter(arrays.values()))
            mask = ref > 0
            valid_fraction = float(mask.mean()) if ref.size else 0.0
            return {"arrays": arrays, "valid_fraction": valid_fraction}
        except ee.EEException as exc:
            last_err = exc
            msg = str(exc).lower()
            if "quota" in msg or "rate" in msg or "too many" in msg or "timed out" in msg:
                time.sleep(2 ** attempt)
                continue
            raise
    raise RuntimeError(f"EE sampleRectangle failed after retries: {last_err}")


def stack_bands(arrays: dict[str, np.ndarray], band_order: list[str]) -> np.ndarray:
    planes = [arrays[b] for b in band_order if b in arrays]
    if not planes:
        raise ValueError("No bands in patch sample")
    return np.stack(planes, axis=0)