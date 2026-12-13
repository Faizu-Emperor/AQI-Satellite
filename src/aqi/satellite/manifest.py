"""Resume manifest for satellite exports."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

MANIFEST_COLUMNS = [
    "station_id",
    "date",
    "status",
    "patch_status",
    "quality_flags",
    "patch_path",
    "aod_047",
    "aod_055",
    "s5p_no2",
    "s5p_co",
    "s5p_aer_ai",
    "s5p_valid_fraction",
    "cloud_fraction",
    "valid_fraction",
    "error",
    "updated_at",
]


def empty_manifest() -> pd.DataFrame:
    return pd.DataFrame(columns=MANIFEST_COLUMNS)


def load_manifest(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return empty_manifest()
    frame = pd.read_csv(path)
    for col in MANIFEST_COLUMNS:
        if col not in frame.columns:
            if col == "patch_status":
                frame[col] = frame.get("status", pd.NA)
            elif col == "quality_flags":
                frame[col] = ""
            else:
                frame[col] = pd.NA
    return frame[MANIFEST_COLUMNS]


def save_manifest(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = frame.copy()
    for col in MANIFEST_COLUMNS:
        if col not in out.columns:
            out[col] = pd.NA
    out[MANIFEST_COLUMNS].to_csv(path, index=False)


def manifest_key(station_id: int, date: str) -> tuple[int, str]:
    return int(station_id), str(date)[:10]


def completed_keys(frame: pd.DataFrame) -> set[tuple[int, str]]:
    """Station-days with a saved patch (ok or partial export); skip on --resume."""
    if frame.empty:
        return set()
    keys: set[tuple[int, str]] = set()
    for row in frame.itertuples(index=False):
        def _s(val: object) -> str:
            if val is None or (isinstance(val, float) and pd.isna(val)):
                return ""
            return str(val)

        st = _s(getattr(row, "status", ""))
        patch_st = _s(getattr(row, "patch_status", ""))
        path = _s(getattr(row, "patch_path", ""))
        if st in ("ok", "partial") or patch_st == "ok":
            if path and Path(path).is_file():
                keys.add(manifest_key(row.station_id, row.date))
            elif st == "ok" and path:
                keys.add(manifest_key(row.station_id, row.date))
    return keys


def upsert_row(frame: pd.DataFrame, row: dict) -> pd.DataFrame:
    row = {col: row.get(col, pd.NA) for col in MANIFEST_COLUMNS if col != "updated_at"}
    row["updated_at"] = datetime.now(timezone.utc).isoformat()
    full_row = {col: row.get(col, pd.NA) for col in MANIFEST_COLUMNS}
    key = manifest_key(full_row["station_id"], full_row["date"])
    if frame.empty:
        return pd.DataFrame([full_row])
    keys = frame.apply(lambda r: manifest_key(r["station_id"], r["date"]), axis=1)
    frame = frame.loc[keys != key]
    return pd.concat([frame, pd.DataFrame([full_row])], ignore_index=True)


def acceptance_summary(manifest: pd.DataFrame, jobs: pd.DataFrame) -> dict[str, float | int]:
    requested = len(jobs)
    if requested == 0:
        return {
            "requested": 0,
            "ok": 0,
            "partial": 0,
            "failed": 0,
            "success_rate": 0.0,
            "meets_95pct": False,
        }
    merged = jobs[["station_id", "date"]].copy()
    merged["date"] = merged["date"].astype(str).str[:10]
    if manifest.empty:
        merged["status"] = pd.NA
    else:
        m = manifest.copy()
        m["date"] = m["date"].astype(str).str[:10]
        merged = merged.merge(m[["station_id", "date", "status"]], on=["station_id", "date"], how="left")
    ok = int((merged["status"] == "ok").sum())
    partial = int((merged["status"] == "partial").sum())
    failed = int((merged["status"] == "failed").sum())
    patch_ok = ok + partial
    rate = patch_ok / requested
    return {
        "requested": requested,
        "ok": ok,
        "partial": partial,
        "failed": failed,
        "success_rate": rate,
        "meets_95pct": rate >= 0.95,
    }