"""OpenAQ fetch orchestration for Stage 1 (API and AWS archive)."""

from __future__ import annotations

import logging
import os
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

from aqi.data.openaq_client import OpenAQClient, OpenAQError, normalize_aliases, pick_sensor
from aqi.labels.archive import (
    concat_hourly_frames,
    daily_location_cache_path,
    date_list_inclusive,
    fetch_archive_hourly,
    filter_locations_for_archive,
    load_daily_location_cache,
    missing_archive_dates,
    save_daily_location_cache,
)
from aqi.labels.timestamps import to_naive_local_timestamp
from aqi.labels.cleaning import (
    aggregate_daily,
    clean_hourly_values,
    drop_flatline_hours,
    hourly_records_to_frame,
)

STATIONS_COLUMNS = ["id", "name", "lat", "lon"]
LABELS_COLUMNS = ["station_id", "date", "pm25", "no2", "n_hours"]
API_FALLBACK_MAX_DAY_SPAN = 31

logger = logging.getLogger(__name__)


def split_days_for_api_windows(days: list[date], *, max_inclusive_span: int = API_FALLBACK_MAX_DAY_SPAN) -> list[list[date]]:
    """Group days so each window's last-first span is at most max_inclusive_span days."""
    unique = sorted(set(days))
    if not unique:
        return []
    chunks: list[list[date]] = []
    start = 0
    i = 0
    while start < len(unique):
        i = start
        while i + 1 < len(unique) and (unique[i + 1] - unique[start]).days < max_inclusive_span:
            i += 1
        chunks.append(unique[start : i + 1])
        start = i + 1
    return chunks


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


def _empty_stations() -> pd.DataFrame:
    return pd.DataFrame(columns=STATIONS_COLUMNS)


def _empty_labels() -> pd.DataFrame:
    return pd.DataFrame(columns=LABELS_COLUMNS)


def _process_hourly_to_daily(
    hourly: pd.DataFrame,
    *,
    max_value: float,
    drop_negative: bool,
    flatline_run: int,
    min_hours: int,
    stats: dict[str, Any],
) -> pd.DataFrame:
    n_raw = len(hourly)
    stats["hour_rows_raw"] = int(stats.get("hour_rows_raw", 0)) + n_raw
    cleaned = clean_hourly_values(hourly, max_value=max_value, drop_negative=drop_negative)
    stats["hour_rows_dropped_cleaning"] = int(stats.get("hour_rows_dropped_cleaning", 0)) + (n_raw - len(cleaned))
    after_flat = drop_flatline_hours(cleaned, flatline_run)
    stats["hour_rows_dropped_flatline"] = int(stats.get("hour_rows_dropped_flatline", 0)) + (
        len(cleaned) - len(after_flat)
    )
    daily = aggregate_daily(after_flat, min_hours=min_hours)
    stats["daily_rows_accum"] = int(stats.get("daily_rows_accum", 0)) + len(daily)
    return daily


def _api_hours_for_dates(
    client: OpenAQClient,
    sensor_id: int,
    days: list[date],
) -> list[dict[str, Any]]:
    if not days:
        return []
    day_set = set(days)
    hours: list[dict[str, Any]] = []
    for window in split_days_for_api_windows(days):
        start = window[0].isoformat()
        end = window[-1].isoformat()
        hours.extend(client.sensor_hours(sensor_id, start, end))
    filtered: list[dict[str, Any]] = []
    for rec in hours:
        period = rec.get("period") or {}
        dt_from = (period.get("datetimeFrom") or {}).get("local") or (period.get("datetimeFrom") or {}).get("utc")
        if not dt_from:
            continue
        ts = to_naive_local_timestamp(dt_from)
        if ts.date() in day_set:
            filtered.append(rec)
    return filtered


def _print_fetch_stats(stats: dict[str, Any]) -> None:
    print("\n--- Stage 1 fetch counts ---")
    for key in (
        "locations_in_bbox",
        "locations_after_pm25_date_filter",
        "archive_files_hit",
        "archive_files_cached",
        "archive_files_404",
        "archive_files_error",
        "locations_daily_cache_hit",
        "api_fallback_hour_rows",
        "api_fallback_failed",
        "hour_rows_raw",
        "hour_rows_dropped_cleaning",
        "hour_rows_dropped_flatline",
        "daily_rows",
        "stations_with_labels",
    ):
        if key in stats:
            print(f"  {key}: {stats[key]}")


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
    source = str(openaq_cfg.get("source", "archive")).lower()
    key_env = secrets.get("openaq_api_key_env_var", "OPENAQ_API_KEY")
    api_key = os.environ.get(key_env, "")

    range_start = pd.Timestamp(dates["start"])
    range_end = pd.Timestamp(dates["end"])
    datetime_from = dates["start"]
    datetime_to = dates["end"]

    if smoke_test:
        datetime_from = range_start.date().isoformat()
        datetime_to = (range_start + pd.Timedelta(days=9)).date().isoformat()
        range_end = pd.Timestamp(datetime_to)

    date_list = date_list_inclusive(datetime_from, datetime_to)

    cache_dir = Path(paths["labels_dir"]) / openaq_cfg.get("cache_subdir", "cache/openaq")
    archive_cache = Path(paths["labels_dir"]) / openaq_cfg.get("archive_cache_subdir", "cache/archive")
    daily_cache_dir = Path(paths["labels_dir"]) / openaq_cfg.get("daily_cache_subdir", "cache/daily")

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
    stats: dict[str, Any] = {
        "source": source,
        "locations_in_bbox": len(locations),
        "smoke_test": smoke_test,
        "datetime_from": datetime_from,
        "datetime_to": datetime_to,
        "hour_rows_raw": 0,
        "hour_rows_dropped_cleaning": 0,
        "hour_rows_dropped_flatline": 0,
        "daily_rows_accum": 0,
        "api_fallback_hour_rows": 0,
        "api_fallback_failed": 0,
    }

    alias_cfg: dict[str, list[str]] = openaq_cfg.get("pollutant_aliases") or {
        "pm25": ["pm25", "pm2.5"],
        "no2": ["no2"],
    }
    pm25_aliases = normalize_aliases(alias_cfg.get("pm25", ["pm25"]))
    pollutant_specs = {
        "pm25": {
            "aliases": pm25_aliases,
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

    sensors_by_loc: dict[int, list[dict[str, Any]]] = {}
    for loc in locations:
        sensors_by_loc[int(loc["id"])] = _location_sensors(loc, client)

    if source == "archive":
        locations = filter_locations_for_archive(
            locations, sensors_by_loc, pm25_aliases, range_start, range_end
        )
    if smoke_test:
        locations = locations[:5]

    stats["locations_after_pm25_date_filter"] = len(locations)
    if not locations:
        stats["daily_rows"] = 0
        stats["stations_with_labels"] = 0
        _print_fetch_stats(stats)
        return _empty_stations(), _empty_labels(), stats

    loc_ids = [int(loc["id"]) for loc in locations]
    archive_status: dict[tuple[int, date], str] = {}
    archive_parsed: dict[int, dict[str, list[pd.DataFrame]]] = {}
    if source == "archive":
        workers = int(openaq_cfg.get("archive_workers", 8))
        archive_status, archive_parsed, counters = fetch_archive_hourly(
            loc_ids, date_list, archive_cache, workers=workers, resume=resume
        )
        stats["archive_files_hit"] = counters.get("hit", 0)
        stats["archive_files_cached"] = counters.get("cached", 0)
        stats["archive_files_404"] = counters.get("not_found", 0)
        stats["archive_files_error"] = counters.get("error", 0)

    daily_cache_settings = {
        "datetime_from": datetime_from,
        "datetime_to": datetime_to,
        "source": source,
        "min_hours": min_hours,
        "flatline_run": flatline_run,
        "drop_negative": drop_negative,
        "drop_flagged": drop_flagged,
        "pm25_max": pollutant_specs["pm25"]["max_value"],
        "no2_max": pollutant_specs["no2"]["max_value"],
    }

    stations: list[dict[str, Any]] = []
    daily_frames: list[pd.DataFrame] = []
    stats["locations_daily_cache_hit"] = 0

    for loc in tqdm(locations, desc="OpenAQ locations", unit="loc"):
        loc_id = int(loc["id"])
        cache_path = daily_location_cache_path(daily_cache_dir, loc_id, daily_cache_settings)
        if resume and cache_path.is_file():
            cached = load_daily_location_cache(cache_path)
            stats["locations_daily_cache_hit"] = int(stats["locations_daily_cache_hit"]) + 1
            if cached is not None and not cached.empty:
                try:
                    stations.append(_station_row(loc))
                except (TypeError, ValueError):
                    pass
                else:
                    daily_frames.append(cached.sort_values("date"))
            continue

        try:
            station = _station_row(loc)
        except (TypeError, ValueError):
            save_daily_location_cache(cache_path, _empty_labels())
            continue
        sensors = sensors_by_loc.get(loc_id) or []
        station_daily: dict[str, pd.DataFrame] = {}

        for pollutant, spec in pollutant_specs.items():
            sensor = pick_sensor(sensors, spec["aliases"])
            if not sensor:
                continue

            hourly_parts: list[pd.DataFrame] = []
            if source == "archive":
                hourly_parts = list((archive_parsed.get(loc_id) or {}).get(pollutant, []))

            missing_days = missing_archive_dates(archive_status, loc_id, date_list) if source == "archive" else []
            if source == "api" or missing_days:
                api_days = date_list if source == "api" else missing_days
                sensor_id = int(sensor["id"])
                try:
                    hours = _api_hours_for_dates(client, sensor_id, api_days)
                except OpenAQError as exc:
                    stats["api_fallback_failed"] = int(stats.get("api_fallback_failed", 0)) + 1
                    win_from = min(api_days).isoformat() if api_days else "?"
                    win_to = max(api_days).isoformat() if api_days else "?"
                    logger.warning(
                        "OpenAQ API fallback failed sensor_id=%s datetime_from=%s datetime_to=%s: %s",
                        sensor_id,
                        win_from,
                        win_to,
                        exc,
                    )
                else:
                    stats["api_fallback_hour_rows"] = int(stats.get("api_fallback_hour_rows", 0)) + len(hours)
                    api_frame = hourly_records_to_frame(hours, drop_flagged=drop_flagged)
                    if not api_frame.empty:
                        hourly_parts.append(api_frame)

            hourly = concat_hourly_frames(hourly_parts)
            daily = _process_hourly_to_daily(
                hourly,
                max_value=spec["max_value"],
                drop_negative=drop_negative,
                flatline_run=flatline_run,
                min_hours=min_hours,
                stats=stats,
            )
            if daily.empty:
                continue
            daily = daily.rename(columns={"value": pollutant, "n_hours": f"n_hours_{pollutant}"})
            station_daily[pollutant] = daily

        if not station_daily:
            save_daily_location_cache(cache_path, _empty_labels())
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
        n_hour_cols = [
            c
            for c in ("n_hours_pm25", "n_hours_no2")
            if c in merged.columns and merged[c].notna().any()
        ]
        if len(n_hour_cols) == 2:
            merged["n_hours"] = merged[n_hour_cols[0]].combine_first(merged[n_hour_cols[1]])
        elif len(n_hour_cols) == 1:
            merged["n_hours"] = merged[n_hour_cols[0]]
        else:
            merged["n_hours"] = pd.NA
        labels_chunk = merged[["station_id", "date", "pm25", "no2", "n_hours"]].sort_values("date")
        save_daily_location_cache(cache_path, labels_chunk)
        daily_frames.append(labels_chunk)

    stations_df = (
        pd.DataFrame(stations).drop_duplicates(subset=["id"]).sort_values("id")
        if stations
        else _empty_stations()
    )
    non_empty_daily = [f for f in daily_frames if f is not None and not f.empty]
    if non_empty_daily:
        labels_df = pd.concat(non_empty_daily, ignore_index=True)
        labels_df["date"] = pd.to_datetime(labels_df["date"]).dt.date
    else:
        labels_df = _empty_labels()

    stats["stations_with_labels"] = len(stations_df)
    stats["daily_rows"] = len(labels_df)
    _print_fetch_stats(stats)
    return stations_df, labels_df, stats