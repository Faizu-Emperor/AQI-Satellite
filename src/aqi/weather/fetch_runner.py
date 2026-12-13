"""Stage 3 weather fetch orchestration."""

from __future__ import annotations

import logging
import math
import time
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

from aqi.weather.blh import load_or_fetch_blh_station
from aqi.weather.calendar import add_calendar_columns
from aqi.weather.era5_land import load_or_fetch_era5_day
from aqi.weather.transform import era5_props_to_row


def load_station_day_jobs(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    labels = pd.read_csv(cfg["paths"]["labels_daily_file"])
    stations = pd.read_csv(cfg["paths"]["stations_file"]).rename(columns={"id": "station_id"})
    labels["date"] = pd.to_datetime(labels["date"]).dt.date.astype(str)
    jobs = labels.merge(stations[["station_id", "lat", "lon"]], on="station_id", how="inner")
    return jobs.sort_values(["date", "station_id"]).reset_index(drop=True), stations


def nan_rates(frame: pd.DataFrame, columns: list[str]) -> pd.Series:
    return frame[columns].isna().mean()


def run_weather_fetch(
    cfg: dict[str, Any],
    *,
    resume: bool,
    smoke_test: bool,
) -> pd.DataFrame:
    import os

    weather_cfg = cfg["weather"]
    paths = cfg["paths"]
    cache_root = Path(paths["features_dir"]) / weather_cfg.get("cache_subdir", "cache/weather")
    cds_key = os.environ.get(cfg.get("secrets", {}).get("cds_api_key_env_var", "CDSAPI_KEY"))

    jobs, stations = load_station_day_jobs(cfg)
    if smoke_test:
        jobs = jobs.head(3)
        dates = jobs["date"].unique().tolist()
    else:
        dates = sorted(jobs["date"].unique())

    date_start = min(dates) if dates else cfg["dates"]["start"]
    date_end = max(dates) if dates else cfg["dates"]["end"]

    max_retries = int(weather_cfg.get("max_retries", 5))
    pause = float(weather_cfg.get("request_pause_sec", 0.2))
    stations_unique = stations[stations["station_id"].isin(jobs["station_id"].unique())].drop_duplicates(
        "station_id"
    )

    fetch_blh = bool(weather_cfg.get("fetch_blh", True))
    blh_by_station: dict[int, dict[str, float]] = {}
    blh_source_by_station: dict[int, str] = {}
    for row in stations_unique.itertuples(index=False):
        sid = int(row.station_id)
        if not fetch_blh:
            blh_by_station[sid] = {}
            blh_source_by_station[sid] = "skipped"
            continue
        try:
            values, src = load_or_fetch_blh_station(
                sid,
                float(row.lat),
                float(row.lon),
                str(date_start)[:10],
                str(date_end)[:10],
                weather_cfg,
                cache_root / "blh",
                cds_key,
                resume=resume,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("BLH fetch failed station_id=%s: %s", sid, exc, exc_info=True)
            values, src = {}, "missing"
        blh_by_station[sid] = values
        blh_source_by_station[sid] = src
        time.sleep(pause)

    era5_by_date: dict[str, dict[str, dict[str, float]]] = {}
    for date_str in dates:
        era5_by_date[date_str] = load_or_fetch_era5_day(
            str(date_str)[:10],
            stations_unique,
            weather_cfg,
            cache_root / "era5",
            resume=resume,
            max_retries=max_retries,
        )
        time.sleep(pause)

    rows: list[dict[str, Any]] = []
    for job in jobs.itertuples(index=False):
        sid = int(job.station_id)
        day = str(job.date)[:10]
        raw = era5_by_date.get(day, {}).get(str(sid), {})
        blh_map = blh_by_station.get(sid, {})
        blh_src = blh_source_by_station.get(sid, "open_meteo")
        if blh_src in ("skipped", "missing"):
            blh = math.nan
        else:
            blh = blh_map.get(day)
            if blh is None:
                blh = math.nan
                if blh_src not in ("skipped", "missing"):
                    blh_src = "missing"
        row = {
            "station_id": sid,
            "date": day,
            **era5_props_to_row(raw, blh, blh_src),
        }
        rows.append(row)

    frame = pd.DataFrame(rows)
    frame = add_calendar_columns(
        frame,
        stubble_months=list(weather_cfg.get("stubble_season_months") or [10, 11]),
    )
    return frame