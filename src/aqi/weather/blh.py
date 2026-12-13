"""Boundary layer height — CDS (optional) with Open-Meteo ERA5 archive fallback."""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

logger = logging.getLogger(__name__)


def aggregate_open_meteo_hourly_blh(times: list[str], values: list[float | None]) -> dict[str, float]:
    """Mean hourly BLH to one value per UTC calendar day."""
    if not times:
        return {}
    frame = pd.DataFrame({"time": times, "blh": values})
    frame = frame.dropna(subset=["blh"])
    if frame.empty:
        return {}
    frame["date"] = pd.to_datetime(frame["time"], utc=True).dt.strftime("%Y-%m-%d")
    daily = frame.groupby("date", as_index=True)["blh"].mean()
    return {str(d): float(v) for d, v in daily.items()}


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
    base_params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "timezone": "UTC",
    }
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = requests.get(
                url,
                params={**base_params, "daily": "boundary_layer_height"},
                timeout=90,
            )
            if resp.status_code == 400:
                logger.info(
                    "Open-Meteo daily BLH not available (HTTP 400); using hourly for lat=%s lon=%s",
                    lat,
                    lon,
                )
                return _fetch_blh_open_meteo_hourly(url, base_params, max_retries)
            resp.raise_for_status()
            daily = resp.json().get("daily", {})
            dates = daily.get("time", [])
            blh_vals = daily.get("boundary_layer_height", [])
            out = {str(d): float(v) for d, v in zip(dates, blh_vals) if v is not None}
            if out:
                return out
            return _fetch_blh_open_meteo_hourly(url, base_params, max_retries)
        except requests.RequestException as exc:
            last_err = exc
            time.sleep(1 + attempt)
    raise RuntimeError(f"Open-Meteo BLH fetch failed: {last_err}")


def _fetch_blh_open_meteo_hourly(
    url: str,
    base_params: dict[str, Any],
    max_retries: int,
) -> dict[str, float]:
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = requests.get(
                url,
                params={**base_params, "hourly": "boundary_layer_height"},
                timeout=90,
            )
            resp.raise_for_status()
            hourly = resp.json().get("hourly", {})
            return aggregate_open_meteo_hourly_blh(
                hourly.get("time", []),
                hourly.get("boundary_layer_height", []),
            )
        except requests.RequestException as exc:
            last_err = exc
            time.sleep(1 + attempt)
    raise RuntimeError(f"Open-Meteo hourly BLH fetch failed: {last_err}")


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
    or download/parse fails — caller should fall back to Open-Meteo or mark missing.
    """
    if not cds_api_key:
        logger.info("CDS BLH skipped: no CDS API key")
        return None
    try:
        import cdsapi  # type: ignore
    except ImportError:
        logger.warning("CDS BLH skipped: cdsapi not installed")
        return None

    try:
        client = cdsapi.Client(
            url="https://cds.climate.copernicus.eu/api",
            key=cds_api_key,
        )
    except Exception as exc:
        logger.warning("CDS BLH client init failed: %s", exc)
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
        logger.warning("CDS BLH parse skipped: xarray not installed")
        return None

    for month in pd.period_range(start, end, freq="M"):
        y, m = month.year, month.month
        nc_path = Path(os.environ.get("TMPDIR", "/tmp")) / f"cds_blh_{lat}_{lon}_{y}_{m}.nc"
        if nc_path.is_file():
            try:
                ds = xr.open_dataset(nc_path)
            except Exception as exc:
                logger.warning("CDS BLH could not open cached netCDF %s: %s", nc_path, exc)
                continue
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
            except Exception as exc:
                logger.warning("CDS BLH retrieve failed %04d-%02d lat=%s lon=%s: %s", y, m, lat, lon, exc)
                continue
            try:
                ds = xr.open_dataset(nc_path)
            except Exception as exc:
                logger.warning("CDS BLH could not open downloaded netCDF %s: %s", nc_path, exc)
                continue
        try:
            var_name = variable
            if variable not in ds:
                candidates = [v for v in ds.data_vars if "blh" in v.lower() or "boundary" in v.lower()]
                if candidates:
                    var_name = candidates[0]
                    logger.info("CDS BLH using variable %s (requested %s)", var_name, variable)
                else:
                    logger.warning(
                        "CDS BLH parse failed %s: variable %r not in dataset (vars=%s)",
                        nc_path,
                        variable,
                        list(ds.data_vars),
                    )
                    continue
            field = ds[var_name]
            spatial_dims = [d for d in field.dims if d in ("latitude", "longitude", "lat", "lon")]
            mean_lat = field.mean(dim=spatial_dims) if spatial_dims else field
            for t in mean_lat.time.values:
                day = pd.Timestamp(t).strftime("%Y-%m-%d")
                val = float(mean_lat.sel(time=t).values)
                by_date[day] = val
        except Exception as exc:
            logger.warning("CDS BLH parse failed for %s: %s", nc_path, exc, exc_info=True)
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
    if not weather_cfg.get("fetch_blh", True):
        return {}, "skipped"

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"blh_station_{station_id}.json"
    if resume and cache_path.is_file():
        with cache_path.open(encoding="utf-8") as f:
            payload = json.load(f)
        return payload.get("values", {}), payload.get("source", "cache")

    source = weather_cfg.get("blh_source", "cds_era5_single_levels")
    values: dict[str, float] | None = None
    blh_src = "missing"

    if source.startswith("cds"):
        values = try_fetch_blh_cds(lat, lon, start_date, end_date, weather_cfg, cds_key)
        if values:
            blh_src = "cds"

    if (values is None or not values) and weather_cfg.get("open_meteo_fallback", True):
        try:
            values = fetch_blh_open_meteo(lat, lon, start_date, end_date, weather_cfg)
            blh_src = "open_meteo"
        except Exception as exc:
            logger.warning(
                "Open-Meteo BLH failed station_id=%s lat=%s lon=%s: %s",
                station_id,
                lat,
                lon,
                exc,
            )
            values = None
            blh_src = "missing"

    if values is None or not values:
        values = {}
        if blh_src != "open_meteo":
            blh_src = "missing"

    cache_path.write_text(json.dumps({"source": blh_src, "values": values}), encoding="utf-8")
    return values, blh_src