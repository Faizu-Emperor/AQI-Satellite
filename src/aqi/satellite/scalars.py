"""MAIAC AOD and Sentinel-5P scalar features."""

from __future__ import annotations

import time
from typing import Any

import ee


def _reduce_point(
    image: ee.Image,
    geometry: ee.Geometry,
    band: str,
    *,
    scale: int,
    max_pixels: int = 1e9,
    max_retries: int = 5,
) -> float | None:
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            stats = image.select(band).reduceRegion(
                reducer=ee.Reducer.mean(),
                geometry=geometry,
                scale=scale,
                maxPixels=max_pixels,
            ).getInfo()
            if not stats or band not in stats or stats[band] is None:
                return None
            return float(stats[band])
        except ee.EEException as exc:
            last_err = exc
            msg = str(exc).lower()
            if "quota" in msg or "rate" in msg or "too many" in msg:
                time.sleep(2 ** attempt)
                continue
            raise
    raise RuntimeError(f"reduceRegion failed: {last_err}")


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


def _s5p_daily(
    collection_id: str,
    band: str,
    qa_band: str | None,
    qa_threshold: float,
    point: ee.Geometry,
    buffer_m: float,
    day_str: str,
) -> tuple[float | None, float | None]:
    region = point.buffer(buffer_m)
    start = ee.Date(day_str)
    end = start.advance(1, "day")
    col = ee.ImageCollection(collection_id).filterBounds(region).filterDate(start, end)
    if int(col.size().getInfo()) == 0:
        return (None, None)
    img = col.first()
    if qa_band:
        qa = img.select(qa_band)
        mask = qa.gte(qa_threshold)
        band_img = img.select(band).updateMask(mask)
        valid = mask.rename("valid")
        stats_valid = valid.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=region,
            scale=7000,
            maxPixels=int(1e9),
        ).getInfo()
        valid_fraction = (
            float(stats_valid["valid"])
            if stats_valid and stats_valid.get("valid") is not None
            else None
        )
        stats_val = band_img.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=region,
            scale=7000,
            maxPixels=int(1e9),
        ).getInfo()
        val = stats_val.get(band) if stats_val else None
        return (float(val) if val is not None else None, valid_fraction)
    stats_val = img.select(band).reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=region,
        scale=7000,
        maxPixels=int(1e9),
    ).getInfo()
    val = stats_val.get(band) if stats_val else None
    return (float(val) if val is not None else None, None)


def s5p_scalars(
    cfg: dict[str, Any],
    point: ee.Geometry,
    buffer_km: float,
    day_str: str,
    *,
    max_retries: int,
) -> dict[str, float | None]:
    buffer_m = buffer_km * 1000.0
    no2_col = cfg["s5p_no2_collection"]
    co_col = cfg["s5p_co_collection"]
    aer_col = cfg["s5p_aer_ai_collection"]
    qa_thr = float(cfg.get("s5p_qa_threshold", 0.75))

    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            no2, vf_no2 = _s5p_daily(
                no2_col,
                "tropospheric_NO2_column_number_density",
                "qa_value",
                qa_thr,
                point,
                buffer_m,
                day_str,
            )
            co, _ = _s5p_daily(
                co_col,
                "CO_column_number_density",
                "qa_value",
                qa_thr,
                point,
                buffer_m,
                day_str,
            )
            aer, _ = _s5p_daily(
                aer_col,
                "absorbing_aerosol_index",
                None,
                qa_thr,
                point,
                buffer_m,
                day_str,
            )
            valid_fracs = [v for v in (vf_no2,) if v is not None]
            s5p_valid_fraction = float(sum(valid_fracs) / len(valid_fracs)) if valid_fracs else None
            return {
                "s5p_no2": no2,
                "s5p_co": co,
                "s5p_aer_ai": aer,
                "s5p_valid_fraction": s5p_valid_fraction,
            }
        except ee.EEException as exc:
            last_err = exc
            msg = str(exc).lower()
            if "quota" in msg or "rate" in msg or "too many" in msg:
                time.sleep(2 ** attempt)
                continue
            raise
    raise RuntimeError(f"S5P scalars failed: {last_err}")