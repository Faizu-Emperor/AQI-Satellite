"""OpenAQ fetch orchestration for Stage 1."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd

from aqi.data.openaq_client import OpenAQClient, normalize_aliases, pick_sensor
from aqi.labels.cleaning import (
    aggregate_daily,
    clean_hourly_values,
    drop_flatline_hours,
    hourly_records_to_frame,
)


def _location_sensors(location: dict[str, Any], client: OpenAQClient) -> list[dict[str, Any]]:
    sensors = location.get("sensors") or []
    if sensors:
        return sensors
    return client.location_sensors(int(location["id"]))


def _station_row(location: dict[str, Any]) -> dict[str, Any]:
    coords = location.get("coordinates") or {}
    return {
        "id": int(location["id"]),
        "name": location.get("name") or f"location_{location['id']}",
        "lat": float(coords.get("latitude")),
        "lon": float(coords.get("longitude")),
    }


def fetch_labels_openaq(
    cfg: dict[str, Any],
    *,
    resume: bool = False,
    smoke_test: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    paths = cfg["paths"]
    bbox = cfg["region"]["bbox"]
    dates = cfg["dates"]
    openaq_cfg = cfg["openaq"]
    labels_cfg = cfg["labels"]
    secrets = cfg["secrets"]
    key_env = secrets.get("openaq_api_key_env_var", "OPENAQ_API_KEY")
    api_key = os.environ.get(key_env, "")

    cache_dir = Path(paths["labels_dir"]) / openaq_cfg.get("cache_subdir", "cache/openaq")

    datetime_from = dates["start"]
    datetime_to = dates["end"]
    if smoke_test:
        datetime_from = pd.Timestamp(datetime_to) - pd.Timedelta(days=30)
        datetime_from = datetime_from.date().isoformat()

    client = OpenAQClient(
        api_key=api_key,
        base_url=openaq_cfg["base_url"],
        cache_dir=cache_dir,
        page_limit=int(openaq_cfg.get("page_limit", 1000)),
        timeout_sec=int(openaq_cfg.get("request_timeout_sec", 60)),
        pause_sec=float(openaq_cfg.get("request_pause_sec", 0.15)),
        max_retries=int(openaq_cfg.get("max_retries", 5)),
        resume=resume,
    )

    locations = client.locations_in_bbox(
        west=bbox["west"],
        south=bbox["south"],
        east=bbox["east"],
        north=bbox["north"],
        iso=openaq_cfg.get("iso", "IN"),
    )
    if smoke_test:
        locations = locations[:5]

    alias_cfg: dict[str, list[str]] = openaq_cfg.get("pollutant_aliases") or {
        "pm25": ["pm25", "pm2.5"],
        "no2": ["no2"],
    }
    pollutant_specs = {
        "pm25": {
            "aliases": normalize_aliases(alias_cfg.get("pm25", ["pm25"])),
            "max_value": float(openaq_cfg.get("pm25_max_ug_m3", 1000)),
        },
        "no2": {
            "aliases": normalize_aliases(alias_cfg.get("no2", ["no2"])),
            "max_value": float(openaq_cfg.get("no2_max_ug_m3", 2000)),
        },
    }

    min_hours = int(labels_cfg.get("require_min_hours", openaq_cfg.get("min_valid_hours_per_day", 18)))
    flatline_run = int(openaq_cfg.get("flatline_min_run_hours", 12))
    drop_negative = bool(labels_cfg.get("drop_negative", True))
    drop_flagged = bool(labels_cfg.get("drop_flagged_hours", True))

    stations: list[dict[str, Any]] = []
    daily_frames: list[pd.DataFrame] = []
    stats: dict[str, Any] = {
        "locations_found": len(locations),
        "sensors_fetched": 0,
        "hour_rows_raw": 0,
        "daily_rows": 0,
        "smoke_test": smoke_test,
        "datetime_from": datetime_from,
        "datetime_to": datetime_to,
    }

    for loc in locations:
        loc_id = int(loc["id"])
        try:
            station = _station_row(loc)
        except (TypeError, ValueError):
            continue
        sensors = _location_sensors(loc, client)
        station_daily: dict[str, pd.DataFrame] = {}

        for pollutant, spec in pollutant_specs.items():
            sensor = pick_sensor(sensors, spec["aliases"])
            if not sensor:
                continue
            sensor_id = int(sensor["id"])
            hours = client.sensor_hours(sensor_id, datetime_from, datetime_to)
            stats["sensors_fetched"] += 1
            stats["hour_rows_raw"] += len(hours)

            hourly = hourly_records_to_frame(hours, drop_flagged=drop_flagged)
            hourly = clean_hourly_values(
                hourly,
                max_value=spec["max_value"],
                drop_negative=drop_negative,
            )
            hourly = drop_flatline_hours(hourly, flatline_run)
            daily = aggregate_daily(hourly, min_hours=min_hours)
            if daily.empty:
                continue
            daily = daily.rename(columns={"value": pollutant, "n_hours": f"n_hours_{pollutant}"})
            station_daily[pollutant] = daily

        if not station_daily:
            continue
        stations.append(station)

        merged = None
        for pollutant, daily in station_daily.items():
            merged = daily if merged is None else merged.merge(daily, on="date", how="outer")
        assert merged is not None
        for col in ("pm25", "no2"):
            if col not in merged.columns:
                merged[col] = pd.NA
        merged["station_id"] = loc_id
        if "n_hours_pm25" in merged.columns and "n_hours_no2" in merged.columns:
            merged["n_hours"] = merged["n_hours_pm25"].combine_first(merged["n_hours_no2"])
        elif "n_hours_pm25" in merged.columns:
            merged["n_hours"] = merged["n_hours_pm25"]
        else:
            merged["n_hours"] = merged.get("n_hours_no2")
        daily_frames.append(
            merged[["station_id", "date", "pm25", "no2", "n_hours"]].sort_values("date")
        )

    stations_df = pd.DataFrame(stations).drop_duplicates(subset=["id"]).sort_values("id")
    if daily_frames:
        labels_df = pd.concat(daily_frames, ignore_index=True)
        labels_df["date"] = pd.to_datetime(labels_df["date"]).dt.date
    else:
        labels_df = pd.DataFrame(columns=["station_id", "date", "pm25", "no2", "n_hours"])

    stats["stations_with_labels"] = len(stations_df)
    stats["daily_rows"] = len(labels_df)
    return stations_df, labels_df, stats