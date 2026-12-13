"""Satellite export manifest quality summaries."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from aqi.satellite.manifest_quality import patch_file_exists
from aqi.satellite.s5p_l3 import S5P_SCALAR_KEYS


def _pct(n: int, total: int) -> float:
    return 100.0 * n / total if total else 0.0


def _series_present(frame: pd.DataFrame, col: str) -> pd.Series:
    if col not in frame.columns:
        return pd.Series(False, index=frame.index)
    s = frame[col]
    return s.notna() & (s.astype(str).str.strip() != "")


def build_quality_report(manifest: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    total = len(manifest)
    status = manifest.get("status", pd.Series(dtype=str)).fillna("").astype(str)
    ok = int((status == "ok").sum())
    partial = int((status == "partial").sum())
    failed = int((status == "failed").sum())

    patch_paths = manifest.get("patch_path", pd.Series(dtype=str)).fillna("").astype(str)
    patch_exists = patch_paths.apply(lambda p: patch_file_exists(p) if p else False)
    zero_vf = pd.to_numeric(manifest.get("valid_fraction"), errors="coerce").fillna(-1) <= 0

    summary_rows: list[dict[str, Any]] = [
        {"metric": "total_records", "value": total},
        {"metric": "status_ok", "value": ok},
        {"metric": "status_partial", "value": partial},
        {"metric": "status_failed", "value": failed},
        {"metric": "patch_files_present", "value": int(patch_exists.sum())},
        {"metric": "zero_valid_fraction_count", "value": int(zero_vf.sum())},
    ]

    for col in ("aod_047", "aod_055", *S5P_SCALAR_KEYS, "s5p_valid_fraction", "cloud_fraction", "valid_fraction"):
        n = int(_series_present(manifest, col).sum())
        summary_rows.append({"metric": f"{col}_present", "value": n})
        summary_rows.append({"metric": f"{col}_present_pct", "value": round(_pct(n, total), 2)})

    flags = manifest.get("quality_flags", pd.Series(dtype=str)).fillna("")
    summary_rows.append(
        {"metric": "s5p_missing_all_flag", "value": int(flags.str.contains("s5p_missing_all").sum())}
    )
    summary_rows.append(
        {"metric": "partial_s5p_flag", "value": int(flags.str.contains("partial_s5p").sum())}
    )

    cloud = pd.to_numeric(manifest.get("cloud_fraction"), errors="coerce")
    if cloud.notna().any():
        summary_rows.append({"metric": "cloud_fraction_mean", "value": float(cloud.mean())})
        summary_rows.append({"metric": "cloud_fraction_median", "value": float(cloud.median())})

    err = manifest.get("error", pd.Series(dtype=str)).fillna("").astype(str)
    s5p_err_rows = int(err.str.contains("s5p", case=False).sum())
    summary_rows.append({"metric": "rows_with_s5p_error_text", "value": s5p_err_rows})

    by_station = (
        manifest.groupby("station_id")
        .agg(
            rows=("date", "count"),
            ok=("status", lambda s: (s == "ok").sum()),
            partial=("status", lambda s: (s == "partial").sum()),
            s5p_no2_ok=("s5p_no2", lambda s: s.notna().sum()),
        )
        .reset_index()
    )
    by_date = (
        manifest.groupby(manifest["date"].astype(str).str[:10])
        .agg(
            rows=("station_id", "count"),
            s5p_no2_ok=("s5p_no2", lambda s: s.notna().sum()),
        )
        .reset_index()
    )

    summary = pd.DataFrame(summary_rows)
    meta = {
        "total": total,
        "ok": ok,
        "partial": partial,
        "failed": failed,
        "by_station": by_station,
        "by_date": by_date,
    }
    return summary, meta