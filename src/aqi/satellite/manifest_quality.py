"""Export status, quality flags, and manifest row assembly."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from aqi.satellite.s5p_l3 import S5P_SCALAR_KEYS, s5p_values_missing


def manifest_needs_s5p_repair(row) -> bool:
    if str(row.get("patch_status", "")) == "failed" or not str(row.get("patch_path", "")).strip():
        return False
    return s5p_values_missing(row.get("s5p_no2"), row.get("s5p_co"), row.get("s5p_aer_ai"))


def compute_quality_flags(
    *,
    valid_fraction: float | None,
    cloud_fraction: float | None,
    s5p_no2: Any,
    s5p_co: Any,
    s5p_aer_ai: Any,
    s5p_errors: dict[str, str] | None,
) -> list[str]:
    flags: list[str] = []
    vf = float(valid_fraction) if valid_fraction is not None else None
    if vf is not None and vf <= 0.0:
        flags.append("zero_valid_fraction")
    if cloud_fraction is not None:
        try:
            if float(cloud_fraction) >= 0.99:
                flags.append("high_cloud_fraction")
        except (TypeError, ValueError):
            pass
    if s5p_values_missing(s5p_no2, s5p_co, s5p_aer_ai):
        flags.append("s5p_missing_all")
    elif s5p_errors:
        flags.append("partial_s5p")
    return flags


def derive_export_status(
    *,
    patch_path: str,
    quality_flags: list[str],
    patch_saved: bool,
) -> tuple[str, str]:
    """
    Returns (status, patch_status).
    status: failed | partial | ok
    patch_status: ok | failed
    """
    patch_status = "ok" if patch_saved and patch_path else "failed"
    if patch_status == "failed":
        return "failed", "failed"
    if "s5p_missing_all" in quality_flags or "partial_s5p" in quality_flags:
        return "partial", "ok"
    if "zero_valid_fraction" in quality_flags:
        return "partial", "ok"
    return "ok", "ok"


def patch_file_exists(patch_path: str) -> bool:
    if not patch_path or not str(patch_path).strip():
        return False
    return Path(patch_path).is_file()


def build_manifest_row(
    *,
    station_id: int,
    date: str,
    patch_path: str,
    patch_saved: bool,
    aod_047: Any,
    aod_055: Any,
    s5p_no2: Any,
    s5p_co: Any,
    s5p_aer_ai: Any,
    s5p_valid_fraction: Any,
    cloud_fraction: Any,
    valid_fraction: Any,
    error: str,
    s5p_errors: dict[str, str] | None = None,
) -> dict[str, Any]:
    flags = compute_quality_flags(
        valid_fraction=valid_fraction,
        cloud_fraction=cloud_fraction,
        s5p_no2=s5p_no2,
        s5p_co=s5p_co,
        s5p_aer_ai=s5p_aer_ai,
        s5p_errors=s5p_errors,
    )
    status, patch_status = derive_export_status(
        patch_path=patch_path,
        quality_flags=flags,
        patch_saved=patch_saved,
    )
    return {
        "station_id": station_id,
        "date": str(date)[:10],
        "status": status,
        "patch_status": patch_status,
        "quality_flags": ",".join(flags) if flags else "",
        "patch_path": patch_path if patch_saved else "",
        "aod_047": aod_047,
        "aod_055": aod_055,
        "s5p_no2": s5p_no2,
        "s5p_co": s5p_co,
        "s5p_aer_ai": s5p_aer_ai,
        "s5p_valid_fraction": s5p_valid_fraction,
        "cloud_fraction": cloud_fraction,
        "valid_fraction": valid_fraction,
        "error": error[:500] if error else "",
    }


def merge_s5p_repair_row(
    existing: dict[str, Any],
    s5p: dict[str, Any],
) -> dict[str, Any]:
    """Update S5P columns and re-derive status/flags; never touch patch_path."""
    s5p_errors = s5p.get("s5p_errors") if isinstance(s5p.get("s5p_errors"), dict) else {}
    err_parts: list[str] = []
    base_err = str(existing.get("error") or "")
    if base_err and not base_err.startswith("s5p:"):
        err_parts.append(base_err)
    if s5p_errors:
        err_parts.append("s5p: " + "; ".join(f"{k}={v}" for k, v in s5p_errors.items()))
    elif not s5p_values_missing(s5p.get("s5p_no2"), s5p.get("s5p_co"), s5p.get("s5p_aer_ai")):
        err_parts = [p for p in err_parts if not p.startswith("s5p:")]

    row = dict(existing)
    row["s5p_no2"] = s5p.get("s5p_no2")
    row["s5p_co"] = s5p.get("s5p_co")
    row["s5p_aer_ai"] = s5p.get("s5p_aer_ai")
    row["s5p_valid_fraction"] = s5p.get("s5p_valid_fraction")
    flags = compute_quality_flags(
        valid_fraction=row.get("valid_fraction"),
        cloud_fraction=row.get("cloud_fraction"),
        s5p_no2=row["s5p_no2"],
        s5p_co=row["s5p_co"],
        s5p_aer_ai=row["s5p_aer_ai"],
        s5p_errors=s5p_errors,
    )
    patch_path = str(row.get("patch_path") or "")
    saved = patch_file_exists(patch_path)
    status, patch_status = derive_export_status(
        patch_path=patch_path,
        quality_flags=flags,
        patch_saved=saved,
    )
    row["status"] = status
    row["patch_status"] = patch_status
    row["quality_flags"] = ",".join(flags) if flags else ""
    row["error"] = "; ".join(err_parts)[:500]
    return row