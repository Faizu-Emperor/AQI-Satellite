"""ERA5-Land daily values from Earth Engine."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import ee
import pandas as pd


def _stations_fc(stations: pd.DataFrame) -> ee.FeatureCollection:
    features = [
        ee.Feature(ee.Geometry.Point([float(row.lon), float(row.lat)]), {"station_id": int(row.station_id)})
        for row in stations.itertuples(index=False)
    ]
    return ee.FeatureCollection(features)


def fetch_era5_day(
    date_str: str,
    stations: pd.DataFrame,
    weather_cfg: dict[str, Any],
    *,
    max_retries: int,
) -> dict[str, dict[str, float]]:
    """Return map station_id -> raw ERA5 band means for one UTC day."""
    bands = list(weather_cfg["variables"])
    scale = int(weather_cfg.get("era5_scale_m", 11132))
    col = ee.ImageCollection(weather_cfg["era5_land_collection"])
    img = col.filterDate(date_str, ee.Date(date_str).advance(1, "day")).first()
    fc = _stations_fc(stations)
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            reduced = img.select(bands).reduceRegions(
                collection=fc,
                reducer=ee.Reducer.mean(),
                scale=scale,
            )
            payload = reduced.getInfo()
            out: dict[str, dict[str, float]] = {}
            for feat in payload.get("features", []):
                sid = str(feat.get("properties", {}).get("station_id"))
                props = feat.get("properties", {})
                out[sid] = {b: float(props[b]) for b in bands if b in props and props[b] is not None}
            return out
        except ee.EEException as exc:
            last_err = exc
            if "quota" in str(exc).lower() or "rate" in str(exc).lower():
                time.sleep(2 ** attempt)
                continue
            raise
    raise RuntimeError(f"ERA5 reduceRegions failed for {date_str}: {last_err}")


def load_or_fetch_era5_day(
    date_str: str,
    stations: pd.DataFrame,
    weather_cfg: dict[str, Any],
    cache_dir: Path,
    *,
    resume: bool,
    max_retries: int,
) -> dict[str, dict[str, float]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"era5_{date_str}.json"
    if resume and cache_path.is_file():
        with cache_path.open(encoding="utf-8") as f:
            return json.load(f)
    data = fetch_era5_day(date_str, stations, weather_cfg, max_retries=max_retries)
    cache_path.write_text(json.dumps(data), encoding="utf-8")
    return data