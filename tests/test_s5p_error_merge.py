from aqi.satellite.manifest_quality import (
    merge_s5p_errors_after_repair,
    merge_s5p_repair_row,
    parse_manifest_error_field,
)


def test_parse_prefixed_and_standalone_s5p_errors():
    err = (
        "s2_window_expanded:3+3d; s5p: s5p_no2=empty; "
        "s5p_co=Image.rename: Invalid band name: '_valid_mask'"
    )
    non_s5p, s5p = parse_manifest_error_field(err)
    assert "s2_window_expanded:3+3d" in non_s5p
    assert s5p["s5p_no2"] == "empty"
    assert "Invalid band name" in s5p["s5p_co"]


def test_merge_clears_old_prefixed_errors_after_full_recovery():
    out = merge_s5p_errors_after_repair(
        "s5p: s5p_no2=bad; s5p_co=bad; s2_note",
        {"s5p_no2": 1e-4, "s5p_co": 2e-3, "s5p_aer_ai": 0.1},
        {},
    )
    assert "s5p:" not in out
    assert out == "s2_note"


def test_merge_clears_standalone_s5p_co_after_co_recovery():
    old = "s5p_co=Image.rename: Invalid band name: '_valid_mask'"
    out = merge_s5p_errors_after_repair(
        old,
        {"s5p_no2": None, "s5p_co": 0.02, "s5p_aer_ai": None},
        {},
    )
    assert "s5p_co" not in out
    assert out == ""


def test_merge_one_product_recovered_other_still_missing():
    out = merge_s5p_errors_after_repair(
        "s5p_co=old invalid band error",
        {"s5p_no2": None, "s5p_co": 1.5, "s5p_aer_ai": None},
        {"s5p_no2": "no valid pixels in buffer", "s5p_aer_ai": "empty collection"},
    )
    assert "Invalid band" not in out
    assert "s5p_co" not in out
    assert "s5p_no2=no valid pixels in buffer" in out
    assert "s5p_aer_ai=empty collection" in out


def test_merge_s5p_repair_row_preserves_patch_and_aod():
    existing = {
        "patch_path": "/data/patches/1/2025-01-01.npy",
        "aod_047": 0.31,
        "aod_055": 0.22,
        "valid_fraction": 0.8,
        "cloud_fraction": 0.1,
        "error": "s5p_co=Image.rename: Invalid band name",
    }
    updated = merge_s5p_repair_row(
        existing,
        {
            "s5p_no2": None,
            "s5p_co": 0.019,
            "s5p_aer_ai": None,
            "s5p_valid_fraction": 0.2,
            "s5p_errors": {"s5p_no2": "no valid pixels in buffer"},
        },
    )
    assert updated["patch_path"] == existing["patch_path"]
    assert updated["aod_047"] == 0.31
    assert updated["valid_fraction"] == 0.8
    assert "Invalid band" not in updated["error"]
    assert "s5p_no2=" in updated["error"]


def test_merge_s5p_repair_row_empty_error_when_all_recovered():
    existing = {
        "patch_path": "/p.npy",
        "valid_fraction": 0.5,
        "error": "s5p: s5p_co=Image.rename: Invalid band name",
    }
    updated = merge_s5p_repair_row(
        existing,
        {
            "s5p_no2": 1.0,
            "s5p_co": 2.0,
            "s5p_aer_ai": 3.0,
            "s5p_valid_fraction": 0.5,
            "s5p_errors": {},
        },
    )
    assert updated["error"] == ""