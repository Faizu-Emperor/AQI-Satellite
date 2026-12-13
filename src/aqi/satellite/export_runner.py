"""Stage 2 export orchestration."""

from __future__ import annotations

import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

import ee
import numpy as np
import pandas as pd

from aqi.satellite.batch_tasks import start_image_export_tasks, wait_for_tasks
from aqi.satellite.manifest import completed_keys, empty_manifest, load_manifest, save_manifest, upsert_row
from aqi.satellite.dates import date_window
from aqi.satellite.s2_patch import DEFAULT_PATCH_CRS
from aqi.satellite.s2_composite import (
    build_s2_composite,
    patch_region,
    reduce_region_mean,
    reproject_for_patch,
    sample_patch_array,
    stack_bands,
)
from aqi.satellite.jobs import load_export_jobs
from aqi.satellite.scalars import maiac_aod, s5p_scalars


def _resolve_paths(cfg: dict[str, Any]) -> dict[str, Path]:
    paths = cfg["paths"]
    drive_root = Path(paths["drive_root"])
    patches_root = drive_root / paths.get("patches_subdir", "patches")
    manifest_drive = drive_root / Path(paths.get("export_manifest", "export_manifest.csv")).name
    manifest_repo = Path(paths["features_dir"]) / "export_manifest.csv"
    return {
        "drive_root": drive_root,
        "patches_root": patches_root,
        "manifest_drive": manifest_drive,
        "manifest_repo": manifest_repo,
    }


def export_station_day(
    row: pd.Series,
    cfg: dict[str, Any],
    paths: dict[str, Path],
    *,
    submit_geotiff_task: bool,
    geotiff_specs: list[dict],
    geotiff_lock: threading.Lock,
) -> dict[str, Any]:
    sat = cfg["satellite"]
    window = int(sat["composite_window_days"])
    patch_size = int(sat["patch_size_px"])
    scale_m = float(sat.get("s2_scale_m", 10))
    buffer_km = float(sat["buffer_km_s5p"])
    bands = list(sat["bands_rgb"]) + list(sat.get("optional_bands") or [])
    max_retries = int(sat.get("max_retries", 5))

    day = datetime.strptime(str(row["date"])[:10], "%Y-%m-%d").date()
    d_from, d_to = date_window(day, window)
    lon, lat = float(row["lon"]), float(row["lat"])
    station_id = int(row["station_id"])
    patch_crs = str(sat.get("patch_crs", DEFAULT_PATCH_CRS))
    point = ee.Geometry.Point([lon, lat])
    region = patch_region(point, patch_size, scale_m, crs=patch_crs)

    composite, _, cloud_frac_img = build_s2_composite(
        sat["sentinel2_collection"],
        point,
        d_from,
        d_to,
        bands,
    )
    composite = reproject_for_patch(composite, scale_m, crs=patch_crs)
    cloud_frac_img = reproject_for_patch(cloud_frac_img, scale_m, crs=patch_crs)

    cloud_fraction_val = reduce_region_mean(
        cloud_frac_img, region, "cloud_fraction", scale=scale_m
    )

    patch_sample = sample_patch_array(
        composite,
        region,
        bands,
        patch_size_px=patch_size,
        max_retries=max_retries,
    )
    patch_arr = stack_bands(patch_sample["arrays"], bands)
    valid_fraction = float(patch_sample["valid_fraction"])

    patch_dir = paths["patches_root"] / str(station_id)
    patch_dir.mkdir(parents=True, exist_ok=True)
    patch_path = patch_dir / f"{row['date']}.npy"
    np.save(patch_path, patch_arr)

    if submit_geotiff_task:
        spec = {
            "description": f"s2_{station_id}_{row['date']}",
            "image": composite.select(sat["bands_rgb"]),
            "region": region,
        }
        with geotiff_lock:
            geotiff_specs.append(spec)

    aod = maiac_aod(
        sat["modis_maiac_collection"],
        point,
        buffer_km * 1000,
        d_from,
        d_to,
        max_retries=max_retries,
    )
    s5p = s5p_scalars(sat, point, buffer_km, str(row["date"])[:10], max_retries=max_retries)
    s5p_errors = s5p.get("s5p_errors") or {}
    error_note = ""
    if isinstance(s5p_errors, dict) and s5p_errors:
        error_note = "s5p: " + "; ".join(f"{k}={v}" for k, v in s5p_errors.items())

    return {
        "station_id": station_id,
        "date": str(row["date"])[:10],
        "status": "ok",
        "patch_path": str(patch_path),
        "aod_047": aod["aod_047"],
        "aod_055": aod["aod_055"],
        "s5p_no2": s5p["s5p_no2"],
        "s5p_co": s5p["s5p_co"],
        "s5p_aer_ai": s5p["s5p_aer_ai"],
        "s5p_valid_fraction": s5p["s5p_valid_fraction"],
        "cloud_fraction": cloud_fraction_val,
        "valid_fraction": valid_fraction,
        "error": error_note[:500],
    }


def run_exports(
    cfg: dict[str, Any],
    *,
    resume: bool,
    smoke_test: bool,
    submit_geotiff_tasks: bool,
) -> pd.DataFrame:
    paths = _resolve_paths(cfg)
    paths["drive_root"].mkdir(parents=True, exist_ok=True)
    sat_cfg = cfg["satellite"]

    jobs = load_export_jobs(cfg)
    if smoke_test:
        jobs = jobs.head(3)

    manifest_path = paths["manifest_drive"]
    manifest = load_manifest(manifest_path) if resume else empty_manifest()
    done = completed_keys(manifest) if resume else set()

    batch_size = int(sat_cfg.get("export_batch_size", 20))
    sleep_sec = float(sat_cfg.get("export_sleep_sec", 2.0))
    max_workers = int(sat_cfg.get("max_workers", 6))
    geotiff_specs: list[dict] = []
    geotiff_lock = threading.Lock()
    manifest_lock = threading.Lock()
    completed_since_save = 0
    failure_print_lock = threading.Lock()

    pending_rows: list[pd.Series] = []
    for _, row in jobs.iterrows():
        key = (int(row["station_id"]), str(row["date"])[:10])
        if key in done:
            continue
        pending_rows.append(row)

    def _run_one(row: pd.Series) -> dict[str, Any]:
        key = (int(row["station_id"]), str(row["date"])[:10])
        try:
            return export_station_day(
                row,
                cfg,
                paths,
                submit_geotiff_task=submit_geotiff_tasks,
                geotiff_specs=geotiff_specs,
                geotiff_lock=geotiff_lock,
            )
        except Exception as exc:  # noqa: BLE001
            tb = traceback.format_exc()
            with failure_print_lock:
                print(
                    f"\n--- Stage 2 export failure station_id={key[0]} date={key[1]} ---\n{tb}",
                    file=sys.stderr,
                )
            return {
                "station_id": key[0],
                "date": key[1],
                "status": "failed",
                "patch_path": "",
                "aod_047": None,
                "aod_055": None,
                "s5p_no2": None,
                "s5p_co": None,
                "s5p_aer_ai": None,
                "s5p_valid_fraction": None,
                "cloud_fraction": None,
                "valid_fraction": None,
                "error": str(exc)[:500],
            }

    nonlocal_manifest = manifest

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_run_one, row) for row in pending_rows]
        for fut in as_completed(futures):
            result = fut.result()
            with manifest_lock:
                nonlocal_manifest = upsert_row(nonlocal_manifest, result)
                completed_since_save += 1
                if completed_since_save >= batch_size:
                    save_manifest(nonlocal_manifest, manifest_path)
                    save_manifest(nonlocal_manifest, paths["manifest_repo"])
                    completed_since_save = 0
                    time.sleep(sleep_sec)

    manifest = nonlocal_manifest
    save_manifest(manifest, manifest_path)
    save_manifest(manifest, paths["manifest_repo"])

    if submit_geotiff_tasks and geotiff_specs:
        tasks = start_image_export_tasks(
            geotiff_specs,
            drive_folder=str(sat_cfg.get("drive_export_folder", "aqi_s2_geotiff")),
            scale_m=float(sat_cfg.get("s2_scale_m", 10)),
            max_started_per_batch=int(sat_cfg.get("ee_task_batch_size", 15)),
            pause_sec=float(sat_cfg.get("ee_task_pause_sec", 5.0)),
        )
        if sat_cfg.get("wait_for_geotiff_tasks", False):
            wait_for_tasks(tasks)

    return manifest