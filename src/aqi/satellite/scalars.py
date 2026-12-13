"""MAIAC AOD and Sentinel-5P scalar features."""

from __future__ import annotations

import time
from typing import Any

import ee

from aqi.satellite.s5p_l3 import (
    S5P_PRODUCT_SPECS,
    S5P_VALID_MASK_BAND,
    aggregate_s5p_valid_fraction,
    finalize_s5p_daily_scalar,
    parse_mask_valid_fraction,
    parse_reduce_mean,
    resolve_data_band,
)


def _reduce_region_stats(
    image: ee.Image,
    geometry: ee.Geometry,
    *,
    scale: int,
    max_pixels: int = int(1e9),
    max_retries: int = 5,
) -> dict | None:
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            return image.reduceRegion(
                reducer=ee.Reducer.mean(),
                geometry=geometry,
                scale=scale,
                maxPixels=max_pixels,
            ).getInfo()
        except ee.EEException as exc:
            last_err = exc
            msg = str(exc).lower()
            if "quota" in msg or "rate" in msg or "too many" in msg or "timed out" in msg:
                time.sleep(2 ** attempt)
                continue
            raise
    raise RuntimeError(f"reduceRegion failed: {last_err}")


def _reduce_point(
    image: ee.Image,
    geometry: ee.Geometry,
    band: str,
    *,
    scale: int,
    max_pixels: int = 1e9,
    max_retries: int = 5,
) -> float | None:
    stats = _reduce_region_stats(
        image.select(band),
        geometry,
        scale=scale,
        max_pixels=max_pixels,
        max_retries=max_retries,
    )
    return parse_reduce_mean(stats, band)


def maiac_aod(
    collection_id: str,
    point: ee.Geometry,
    buffer_m: float,
    date_from: str,
    date_to: str,
    *,
    max_retries: int,
) -> dict[str, float | None]:
    region = point.buffer(buffer_m)
    col = ee.ImageCollection(collection_id).filterBounds(region).filterDate(date_from, date_to)
    img = col.select(["Optical_Depth_047", "Optical_Depth_055"]).median()
    aod_047 = _reduce_point(img, region, "Optical_Depth_047", scale=1000, max_retries=max_retries)
    aod_055 = _reduce_point(img, region, "Optical_Depth_055", scale=1000, max_retries=max_retries)
    return {"aod_047": aod_047, "aod_055": aod_055}


def _s5p_l3_daily(
    collection_id: str,
    band: str,
    point: ee.Geometry,
    buffer_m: float,
    day_str: str,
    *,
    scale: int = 7000,
    max_retries: int = 5,
) -> tuple[float | None, float | None, str | None]:
    """
    L3 S5P daily scalar from all same-day scenes (collection mean), native mask kept.
    Returns (value, valid_fraction, error_message).
    """
    region = point.buffer(buffer_m)
    start = ee.Date(day_str)
    end = start.advance(1, "day")
    col = ee.ImageCollection(collection_id).filterBounds(region).filterDate(start, end)
    n_images = int(col.size().getInfo())
    if n_images == 0:
        return None, None, "empty collection"

    band_names = ee.Image(col.first()).bandNames().getInfo()
    data_band = resolve_data_band(band_names, band)
    if data_band is None:
        return None, None, f"band {band!r} not found (have {band_names})"

    def _select_band(image: ee.Image) -> ee.Image:
        return ee.Image(image).select(data_band)

    daily_composite = col.map(_select_band).mean()
    band_img = daily_composite
    mask_img = band_img.mask().rename(S5P_VALID_MASK_BAND)
    try:
        stats_mask = _reduce_region_stats(mask_img, region, scale=scale, max_retries=max_retries)
        valid_fraction = parse_mask_valid_fraction(stats_mask, S5P_VALID_MASK_BAND)
        stats_val = _reduce_region_stats(band_img, region, scale=scale, max_retries=max_retries)
        value = parse_reduce_mean(stats_val, data_band)
        return finalize_s5p_daily_scalar(value, valid_fraction)
    except ee.EEException as exc:
        return None, None, str(exc)


def _fetch_s5p_product(
    collection_id: str,
    band: str,
    point: ee.Geometry,
    buffer_m: float,
    day_str: str,
    *,
    max_retries: int,
) -> tuple[float | None, float | None, str | None]:
    last_err: str | None = None
    for attempt in range(max_retries):
        try:
            return _s5p_l3_daily(
                collection_id,
                band,
                point,
                buffer_m,
                day_str,
                max_retries=1,
            )
        except ee.EEException as exc:
            msg = str(exc).lower()
            last_err = str(exc)
            if "quota" in msg or "rate" in msg or "too many" in msg or "timed out" in msg:
                time.sleep(2 ** attempt)
                continue
            return None, None, str(exc)
    return None, None, last_err or "S5P fetch failed after retries"


def s5p_scalars(
    cfg: dict[str, Any],
    point: ee.Geometry,
    buffer_km: float,
    day_str: str,
    *,
    max_retries: int,
) -> dict[str, float | None | dict[str, str]]:
    buffer_m = buffer_km * 1000.0
    out: dict[str, float | None | dict[str, str]] = {
        "s5p_no2": None,
        "s5p_co": None,
        "s5p_aer_ai": None,
        "s5p_valid_fraction": None,
        "s5p_errors": {},
    }
    errors: dict[str, str] = {}
    valid_fracs: list[float | None] = []

    for result_key, cfg_key, band in S5P_PRODUCT_SPECS:
        collection_id = cfg[cfg_key]
        value, vf, err = _fetch_s5p_product(
            collection_id,
            band,
            point,
            buffer_m,
            day_str,
            max_retries=max_retries,
        )
        out[result_key] = value
        valid_fracs.append(vf)
        if err:
            errors[result_key] = err

    out["s5p_valid_fraction"] = aggregate_s5p_valid_fraction(valid_fracs)
    out["s5p_errors"] = errors
    return out