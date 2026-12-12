"""Boundary layer height — CDS (optional) with Open-Meteo ERA5 archive fallback."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests


def fetch_blh_open_meteo(
    lat: float,
    lon: float,
    start_date: str,
    end_date: str,
    weather_cfg: dict[str, Any],
    *,
    max_retries: int = 5,
) -> dict[str, float]:
    url = weather_cfg.get("open_meteo_archive_url", "https://archive-api.open-meteo.com/v1/archive")
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "daily": "boundary_layer_height",
        "timezone": "UTC",
    }
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, params=params, timeout=90)
            resp.raise_for_status()
            daily = resp.json().get("daily", {})
            dates = daily.get("time", [])
            values = daily.get("boundary_layer_height", [])
            return {str(d): float(v) for d, v in zip(dates, values) if v is not None}
        except requests.RequestException as exc:
            last_err = exc
            time.sleep(1 + attempt)
    raise RuntimeError(f"Open-Meteo BLH fetch failed: {last_err}")


def try_fetch_blh_cds(
    lat: float,
    lon: float,
    start_date: str,
    end_date: str,
    weather_cfg: dict[str, Any],
    cds_api_key: str | None,
) -> dict[str, float] | None:
    """
    Optional CDS ERA5 single-level BLH (daily). Returns None if cdsapi is unavailable
    or download fails — caller should fall back to Open-Meteo.
    """
    if not cds_api_key:
        return None
    try:
        import cdsapi  # type: ignore
    except ImportError:
        return None

    # One-month-at-a-time small-area extract around the station (slow; cached per station).
    try:
        client = cdsapi.Client(
            url="https://cds.climate.copernicus.eu/api",
            key=cds_api_key,
        )
    except Exception:
        return None

    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    by_date: dict[str, float] = {}
    pad = 0.25
    area = [lat + pad, lon - pad, lat - pad, lon + pad]
    variable = weather_cfg.get("cds_blh_variable", "boundary_layer_height")
    dataset = weather_cfg.get("cds_dataset", "reanalysis-era5-single-levels")

    try:
        import xarray as xr  # type: ignore
    except ImportError:
        return None

    for month in pd.period_range(start, end, freq="M"):
        y, m = month.year, month.month
        nc_path = Path(os.environ.get("TMPDIR", "/tmp")) / f"cds_blh_{lat}_{lon}_{y}_{m}.nc"
        if nc_path.is_file():
            ds = xr.open_dataset(nc_path)
        else:
            try:
                client.retrieve(
                    dataset,
                    {
                        "product_type": "reanalysis",
                        "variable": variable,
                        "year": str(y),
                        "month": f"{m:02d}",
                        "day": [f"{d:02d}" for d in range(1, 32)],
                        "time": ["00:00", "06:00", "12:00", "18:00"],
                        "area": area,
                        "format": "netcdf",
                    },
                    str(nc_path),
                )
            except Exception:
                continue
            ds = xr.open_dataset(nc_path)
        try:
            if variable not in ds:
                continue
            field = ds[variable]
            mean_lat = field.mean(dim=[d for d in field.dims if d in ("latitude", "longitude")])
            for t in mean_lat.time.values:
                day = pd.Timestamp(t).strftime("%Y-%m-%d")
                val = float(mean_lat.sel(time=t).values)
                by_date[day] = val
        finally:
            ds.close()
    return by_date if by_date else None


def load_or_fetch_blh_station(
    station_id: int,
    lat: float,
    lon: float,
    start_date: str,
    end_date: str,
    weather_cfg: dict[str, Any],
    cache_dir: Path,
    cds_key: str | None,
    *,
    resume: bool,
) -> tuple[dict[str, float], str]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"blh_station_{station_id}.json"
    if resume and cache_path.is_file():
        with cache_path.open(encoding="utf-8") as f:
            payload = json.load(f)
        return payload.get("values", {}), payload.get("source", "cache")

    source = weather_cfg.get("blh_source", "cds_era5_single_levels")
    values: dict[str, float] | None = None
    blh_src = "open_meteo"
    if source.startswith("cds"):
        values = try_fetch_blh_cds(lat, lon, start_date, end_date, weather_cfg, cds_key)
        if values:
            blh_src = "cds"

    if values is None and weather_cfg.get("open_meteo_fallback", True):
        values = fetch_blh_open_meteo(lat, lon, start_date, end_date, weather_cfg)
        blh_src = "open_meteo"

    if values is None:
        values = {}

    cache_path.write_text(json.dumps({"source": blh_src, "values": values}), encoding="utf-8")
    return values, blh_src