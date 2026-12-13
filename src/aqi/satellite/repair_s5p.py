"""Repair missing Sentinel-5P manifest fields without touching patch files."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pandas as pd

from aqi.satellite.manifest import load_manifest, manifest_key, save_manifest, upsert_row
from aqi.satellite.manifest_quality import manifest_needs_s5p_repair, merge_s5p_repair_row
from aqi.satellite.s5p_l3 import s5p_values_missing
from aqi.satellite.scalars import s5p_scalars


def repair_s5p_manifest(
    cfg: dict[str, Any],
    manifest: pd.DataFrame,
    stations: pd.DataFrame,
    *,
    limit: int | None = None,
    resume: bool,
    repaired_keys: set[tuple[int, str]] | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    Update S5P columns for rows missing all S5P scalars. Never modifies patch_path files.
    """
    sat = cfg["satellite"]
    buffer_km = float(sat.get("buffer_km_s5p", 5))
    max_retries = int(sat.get("max_retries", 5))
    pause = float(cfg.get("weather", {}).get("request_pause_sec", 0.2))

    stats = {"attempted": 0, "repaired_full": 0, "repaired_partial": 0, "failed": 0, "skipped": 0}
    done = repaired_keys or set()
    if "station_id" not in stations.columns and "id" in stations.columns:
        stations = stations.rename(columns={"id": "station_id"})
    station_map = stations.set_index("station_id")[["lat", "lon"]].to_dict("index")

    targets = manifest[manifest.apply(manifest_needs_s5p_repair, axis=1)]
    if limit is not None:
        targets = targets.head(int(limit))

    out = manifest.copy()
    for row in targets.itertuples(index=False):
        key = manifest_key(int(row.station_id), str(row.date))
        if resume and key in done:
            stats["skipped"] += 1
            continue
        loc = station_map.get(int(row.station_id))
        if not loc:
            stats["failed"] += 1
            continue
        stats["attempted"] += 1
        import ee

        point = ee.Geometry.Point([float(loc["lon"]), float(loc["lat"])])
        try:
            s5p = s5p_scalars(sat, point, buffer_km, str(row.date)[:10], max_retries=max_retries)
        except Exception as exc:  # noqa: BLE001
            stats["failed"] += 1
            existing = out.loc[
                (out["station_id"] == row.station_id) & (out["date"].astype(str).str[:10] == str(row.date)[:10])
            ].iloc[0].to_dict()
            existing["error"] = f"s5p_repair_failed: {exc}"[:500]
            out = upsert_row(out, existing)
            continue

        idx_mask = (out["station_id"] == row.station_id) & (
            out["date"].astype(str).str[:10] == str(row.date)[:10]
        )
        existing = out.loc[idx_mask].iloc[0].to_dict()
        updated = merge_s5p_repair_row(existing, s5p)
        out = upsert_row(out, updated)
        done.add(key)
        if s5p_values_missing(updated.get("s5p_no2"), updated.get("s5p_co"), updated.get("s5p_aer_ai")):
            stats["failed"] += 1
        elif updated.get("status") == "ok":
            stats["repaired_full"] += 1
        else:
            stats["repaired_partial"] += 1
        time.sleep(pause)

    return out, stats


def load_stations(cfg: dict[str, Any]) -> pd.DataFrame:
    return pd.read_csv(cfg["paths"]["stations_file"])