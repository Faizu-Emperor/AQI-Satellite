import pandas as pd

from aqi.satellite.manifest import upsert_row
from aqi.satellite.manifest_quality import build_manifest_row, merge_s5p_repair_row
from aqi.satellite.manifest_quality import manifest_needs_s5p_repair


def test_build_manifest_row_ok_when_patch_and_s5p_present():
    row = build_manifest_row(
        station_id=1,
        date="2025-12-01",
        patch_path="/tmp/p.npy",
        patch_saved=True,
        aod_047=0.1,
        aod_055=0.1,
        s5p_no2=1e-5,
        s5p_co=1e-3,
        s5p_aer_ai=0.5,
        s5p_valid_fraction=0.8,
        cloud_fraction=0.2,
        valid_fraction=0.9,
        error="",
        s5p_errors={},
    )
    assert row["status"] == "ok"
    assert row["patch_status"] == "ok"
    assert row["quality_flags"] == ""


def test_build_manifest_row_partial_when_s5p_missing():
    row = build_manifest_row(
        station_id=1,
        date="2025-12-01",
        patch_path="/tmp/p.npy",
        patch_saved=True,
        aod_047=0.1,
        aod_055=None,
        s5p_no2=None,
        s5p_co=None,
        s5p_aer_ai=None,
        s5p_valid_fraction=None,
        cloud_fraction=0.2,
        valid_fraction=0.5,
        error="s5p: s5p_no2=empty",
        s5p_errors={"s5p_no2": "empty"},
    )
    assert row["status"] == "partial"
    assert "s5p_missing_all" in row["quality_flags"]


def test_zero_valid_fraction_flag_without_dropping_patch():
    row = build_manifest_row(
        station_id=2,
        date="2025-12-02",
        patch_path="/tmp/p2.npy",
        patch_saved=True,
        aod_047=None,
        aod_055=None,
        s5p_no2=1.0,
        s5p_co=1.0,
        s5p_aer_ai=1.0,
        s5p_valid_fraction=1.0,
        cloud_fraction=1.0,
        valid_fraction=0.0,
        error="",
        s5p_errors={},
    )
    assert row["status"] == "partial"
    assert "zero_valid_fraction" in row["quality_flags"]


def test_merge_s5p_repair_preserves_patch_path():
    existing = {
        "station_id": 1,
        "date": "2025-12-01",
        "patch_path": "/data/patches/1/2025-12-01.npy",
        "aod_047": 0.2,
        "valid_fraction": 0.7,
        "cloud_fraction": 0.1,
        "status": "partial",
    }
    updated = merge_s5p_repair_row(
        existing,
        {"s5p_no2": 1e-4, "s5p_co": 2e-3, "s5p_aer_ai": 0.1, "s5p_valid_fraction": 0.5, "s5p_errors": {}},
    )
    assert updated["patch_path"] == existing["patch_path"]
    assert updated["aod_047"] == 0.2
    assert updated["s5p_no2"] == 1e-4


def test_manifest_needs_s5p_repair():
    row = pd.Series(
        {
            "patch_status": "ok",
            "patch_path": "/x.npy",
            "s5p_no2": None,
            "s5p_co": None,
            "s5p_aer_ai": None,
        }
    )
    assert manifest_needs_s5p_repair(row)


def test_upsert_row_idempotent():
    frame = pd.DataFrame()
    row = build_manifest_row(
        station_id=1,
        date="2025-01-01",
        patch_path="/a.npy",
        patch_saved=True,
        aod_047=None,
        aod_055=None,
        s5p_no2=1.0,
        s5p_co=None,
        s5p_aer_ai=None,
        s5p_valid_fraction=None,
        cloud_fraction=None,
        valid_fraction=0.5,
        error="",
        s5p_errors={"s5p_co": "x"},
    )
    f1 = upsert_row(frame, row)
    row["s5p_co"] = 2.0
    f2 = upsert_row(f1, row)
    assert len(f2) == 1
    assert float(f2.iloc[0]["s5p_co"]) == 2.0