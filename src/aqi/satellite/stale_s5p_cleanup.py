"""Remove stale S5P error text from manifest rows (no Earth Engine)."""

from __future__ import annotations

import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from aqi.satellite.manifest import MANIFEST_COLUMNS
from aqi.satellite.manifest_quality import merge_s5p_errors_after_repair
from aqi.satellite.s5p_l3 import S5P_SCALAR_KEYS


def cleanup_stale_s5p_errors_row(row: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Refresh error from current scalars only; other manifest columns unchanged."""
    old_error = str(row.get("error") or "")
    s5p_values = {key: row.get(key) for key in S5P_SCALAR_KEYS}
    new_error = merge_s5p_errors_after_repair(old_error, s5p_values, {})
    if new_error == old_error:
        return row, False
    out = dict(row)
    out["error"] = new_error[:500]
    return out, True


def cleanup_stale_s5p_errors_manifest(manifest: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    changed = 0
    updated_rows: list[dict[str, Any]] = []
    for record in manifest.to_dict(orient="records"):
        cleaned, did_change = cleanup_stale_s5p_errors_row(record)
        if did_change:
            changed += 1
        updated_rows.append(cleaned)
    if not updated_rows:
        return manifest.copy(), 0
    out = pd.DataFrame(updated_rows)
    for col in MANIFEST_COLUMNS:
        if col not in out.columns:
            out[col] = manifest[col] if col in manifest.columns else pd.NA
    return out[MANIFEST_COLUMNS], changed


def backup_manifest_file(path: Path) -> Path | None:
    if not path.is_file():
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup = path.with_name(f"{path.stem}.bak-{stamp}{path.suffix}")
    shutil.copy2(path, backup)
    return backup