"""OpenAQ AWS public archive (daily location CSV.gz) for Stage 1."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from aqi.data.openaq_client import pick_sensor
from aqi.labels.timestamps import normalize_hourly_timestamps, to_naive_local_timestamp

ARCHIVE_BASE = "https://openaq-data-archive.s3.amazonaws.com/records/csv.gz"
ARCHIVE_COLUMNS = [
    "location_id",
    "sensors_id",
    "location",
    "datetime",
    "lat",
    "lon",
    "parameter",
    "units",
    "value",
]
PARAMETERS = {"pm25", "no2", "pm2.5"}


def parse_archive_datetime(raw: str) -> pd.Timestamp:
    return to_naive_local_timestamp(raw)


def archive_file_url(location_id: int, day: date) -> str:
    y, m, d = day.year, day.month, day.day
    return (
        f"{ARCHIVE_BASE}/locationid={location_id}/year={y}/month={m:02d}/"
        f"location-{location_id}-{y:04d}{m:02d}{d:02d}.csv.gz"
    )


def archive_cache_path(cache_dir: Path, location_id: int, day: date) -> Path:
    return cache_dir / f"location-{location_id}-{day:%Y%m%d}.csv.gz"


def _location_datetime_bound(loc: dict[str, Any], key: str) -> pd.Timestamp | None:
    field = loc.get(key)
    if not field:
        return None
    if isinstance(field, dict):
        text = field.get("local") or field.get("utc")
    else:
        text = field
    if not text:
        return None
    return pd.to_datetime(str(text).split("+")[0].replace("Z", ""), utc=False)


def filter_locations_for_archive(
    locations: list[dict[str, Any]],
    sensors_by_loc: dict[int, list[dict[str, Any]]],
    pm25_aliases: set[str],
    range_start: pd.Timestamp,
    range_end: pd.Timestamp,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for loc in locations:
        loc_id = int(loc["id"])
        sensors = sensors_by_loc.get(loc_id) or loc.get("sensors") or []
        if not pick_sensor(sensors, pm25_aliases):
            continue
        first = _location_datetime_bound(loc, "datetimeFirst")
        last = _location_datetime_bound(loc, "datetimeLast")
        if first is not None and first > range_end:
            continue
        if last is not None and last < range_start:
            continue
        out.append(loc)
    return out


def _download_archive_day(
    location_id: int,
    day: date,
    cache_dir: Path,
    *,
    resume: bool,
    timeout_sec: int = 60,
) -> tuple[str, Path | None]:
    """Returns status: hit | cached | not_found | error."""
    path = archive_cache_path(cache_dir, location_id, day)
    if resume and path.is_file():
        return "cached", path
    url = archive_file_url(location_id, day)
    try:
        resp = requests.get(url, timeout=timeout_sec)
    except requests.RequestException:
        return "error", None
    if resp.status_code == 404:
        return "not_found", None
    resp.raise_for_status()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(resp.content)
    return "hit", path


def read_archive_gz(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, compression="gzip")


def archive_gz_to_hourly_frames(path: Path) -> dict[str, pd.DataFrame]:
    """Per-parameter hourly frames with timestamp_local, value, date_local."""
    raw = read_archive_gz(path)
    if raw.empty:
        return {}
    colmap = {c.lower(): c for c in raw.columns}
    param_col = colmap.get("parameter", "parameter")
    dt_col = colmap.get("datetime", "datetime")
    val_col = colmap.get("value", "value")
    rows_by_param: dict[str, list[dict[str, Any]]] = {}
    for _, row in raw.iterrows():
        param = str(row[param_col]).strip().lower()
        if param == "pm2.5":
            param = "pm25"
        if param not in ("pm25", "no2"):
            continue
        try:
            val = float(row[val_col])
        except (TypeError, ValueError):
            continue
        ts = parse_archive_datetime(row[dt_col])
        rows_by_param.setdefault(param, []).append(
            {"timestamp_local": ts, "value": val, "date_local": ts.date()}
        )
    out: dict[str, pd.DataFrame] = {}
    for param, rows in rows_by_param.items():
        if not rows:
            continue
        frame = pd.DataFrame(rows)
        frame = normalize_hourly_timestamps(frame).sort_values("timestamp_local").reset_index(drop=True)
        out[param] = frame
    return out


def fetch_archive_hourly(
    location_ids: list[int],
    date_list: list[date],
    cache_dir: Path,
    *,
    workers: int,
    resume: bool,
) -> tuple[dict[tuple[int, date], str], dict[int, dict[str, list[pd.DataFrame]]], dict[str, int]]:
    """
    Download/cache daily archives. Returns status per (loc, day), parsed hourly chunks,
    and counters hit/cached/not_found/error.
    """
    counters = {"hit": 0, "cached": 0, "not_found": 0, "error": 0}
    status_map: dict[tuple[int, date], str] = {}
    parsed: dict[int, dict[str, list[pd.DataFrame]]] = {lid: {} for lid in location_ids}

    tasks = [(lid, d) for lid in location_ids for d in date_list]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(_download_archive_day, lid, d, cache_dir, resume=resume): (lid, d)
            for lid, d in tasks
        }
        for fut in as_completed(futures):
            lid, d = futures[fut]
            try:
                status, path = fut.result()
            except Exception:
                status, path = "error", None
            counters[status] = counters.get(status, 0) + 1
            status_map[(lid, d)] = status
            if status in ("hit", "cached") and path is not None:
                frames = archive_gz_to_hourly_frames(path)
                for param, frame in frames.items():
                    parsed[lid].setdefault(param, []).append(frame)

    return status_map, parsed, counters


def concat_hourly_frames(frames: list[pd.DataFrame]) -> pd.DataFrame:
    if not frames:
        return pd.DataFrame(columns=["timestamp_local", "value", "date_local"])
    parts = [normalize_hourly_timestamps(f) for f in frames if f is not None and not f.empty]
    if not parts:
        return pd.DataFrame(columns=["timestamp_local", "value", "date_local"])
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values("timestamp_local").reset_index(drop=True)


def missing_archive_dates(
    status_map: dict[tuple[int, date], str],
    location_id: int,
    date_list: list[date],
) -> list[date]:
    missing: list[date] = []
    for d in date_list:
        st = status_map.get((location_id, d), "not_found")
        if st == "not_found" or st == "error":
            missing.append(d)
    return missing


def date_list_inclusive(start: str, end: str) -> list[date]:
    return [d.date() for d in pd.date_range(start, end, freq="D")]


def daily_location_cache_key(settings: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()[:16]


def daily_location_cache_path(cache_dir: Path, location_id: int, settings: dict[str, Any]) -> Path:
    suffix = daily_location_cache_key(settings)
    return cache_dir / f"{location_id}_{suffix}.parquet"


def load_daily_location_cache(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    return pd.read_parquet(path)


def save_daily_location_cache(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)