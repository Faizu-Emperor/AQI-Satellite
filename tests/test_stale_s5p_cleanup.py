import pandas as pd

from aqi.satellite.manifest import MANIFEST_COLUMNS
from aqi.satellite.stale_s5p_cleanup import (
    cleanup_stale_s5p_errors_manifest,
    cleanup_stale_s5p_errors_row,
)


def _row(**kwargs):
    base = {
        "station_id": 6978,
        "date": "2026-07-26",
        "status": "partial",
        "patch_status": "ok",
        "quality_flags": "partial_s5p,s5p_missing_all",
        "patch_path": "/drive/patches/6978/2026-07-26.npy",
        "aod_047": 0.15,
        "aod_055": 0.12,
        "s5p_no2": None,
        "s5p_co": 0.031,
        "s5p_aer_ai": 0.42,
        "s5p_valid_fraction": 0.25,
        "cloud_fraction": 0.08,
        "valid_fraction": 0.55,
        "error": "s5p_co=Image.rename: Invalid band name: '_valid_mask'",
        "updated_at": "2026-01-01T00:00:00+00:00",
    }
    base.update(kwargs)
    return base


def test_station_6978_removes_stale_co_error_keeps_other_columns():
    row = _row()
    cleaned, changed = cleanup_stale_s5p_errors_row(row)
    assert changed
    assert "Invalid band" not in cleaned["error"]
    assert cleaned["error"] == ""
    assert cleaned["s5p_co"] == 0.031
    assert cleaned["s5p_aer_ai"] == 0.42
    assert cleaned["status"] == "partial"
    assert cleaned["quality_flags"] == "partial_s5p,s5p_missing_all"
    assert cleaned["patch_path"] == row["patch_path"]
    assert cleaned["aod_047"] == 0.15
    assert cleaned["valid_fraction"] == 0.55


def test_retains_error_for_missing_product_while_clearing_recovered():
    stale_co = "s5p_co=Image.rename: Invalid band name"
    row = _row(
        error=f"{stale_co}; s5p: s5p_no2=no valid pixels in buffer",
        s5p_no2=None,
    )
    cleaned, changed = cleanup_stale_s5p_errors_row(row)
    assert changed
    assert "Invalid band" not in cleaned["error"]
    assert "s5p_no2=no valid pixels in buffer" in cleaned["error"]
    assert "s5p_co" not in cleaned["error"]


def test_preserves_non_s5p_errors():
    row = _row(
        error="s2_window_expanded:3+3d; s5p_co=Image.rename: Invalid band name",
    )
    cleaned, changed = cleanup_stale_s5p_errors_row(row)
    assert changed
    assert "s2_window_expanded:3+3d" in cleaned["error"]
    assert "Invalid band" not in cleaned["error"]


def test_manifest_cleanup_counts_changed_rows():
    frame = pd.DataFrame(
        [
            _row(),
            _row(station_id=1, date="2026-01-01", error="", s5p_co=1.0),
        ]
    )
    for col in MANIFEST_COLUMNS:
        if col not in frame.columns:
            frame[col] = pd.NA
    out, n = cleanup_stale_s5p_errors_manifest(frame[MANIFEST_COLUMNS])
    assert n == 1
    row6978 = out[out["station_id"] == 6978].iloc[0]
    assert row6978["error"] == ""