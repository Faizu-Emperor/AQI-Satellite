import os
from pathlib import Path

import pytest

from aqi.satellite.manifest_quality import merge_s5p_repair_row
from aqi.satellite.s5p_l3 import finalize_s5p_daily_scalar


def test_finalize_s5p_daily_scalar_no_valid_pixels():
    value, vf, err = finalize_s5p_daily_scalar(1.5e-4, 0.0)
    assert value is None
    assert vf is None
    assert err == "no valid pixels in buffer"


def test_finalize_s5p_daily_scalar_all_masked():
    value, vf, err = finalize_s5p_daily_scalar(None, None)
    assert value is None
    assert err == "no valid pixels in buffer"


def test_finalize_s5p_daily_scalar_success():
    value, vf, err = finalize_s5p_daily_scalar(2.0e-4, 0.35)
    assert value == 2.0e-4
    assert vf == 0.35
    assert err is None


def test_finalize_s5p_partial_composite_valid_fraction():
    """Partially valid composite still yields scalar when vf > 0."""
    value, vf, err = finalize_s5p_daily_scalar(1.1e-4, 0.08)
    assert value == 1.1e-4
    assert vf == 0.08
    assert err is None


def test_s5p_l3_daily_uses_collection_mean_not_single_image():
    text = Path("src/aqi/satellite/scalars.py").read_text(encoding="utf-8")
    assert "col.map(_select_band).mean()" in text
    assert "band_img = daily_composite" in text
    assert text.count("col.first()") == 1


def test_merge_s5p_repair_clears_old_s5p_errors_on_success():
    existing = {
        "station_id": 6986,
        "date": "2026-06-05",
        "patch_path": "/patches/6986/2026-06-05.npy",
        "valid_fraction": 0.5,
        "cloud_fraction": 0.2,
        "error": "s5p: s5p_no2=invalid band; s2_window_expanded:3+3d",
        "status": "partial",
    }
    s5p = {
        "s5p_no2": 1.2e-4,
        "s5p_co": 2.0e-3,
        "s5p_aer_ai": 0.2,
        "s5p_valid_fraction": 0.4,
        "s5p_errors": {},
    }
    updated = merge_s5p_repair_row(existing, s5p)
    assert "s5p:" not in updated["error"]
    assert "s2_window_expanded" in updated["error"]


def test_merge_s5p_repair_keeps_unrelated_errors():
    existing = {
        "patch_path": "/x.npy",
        "valid_fraction": 0.5,
        "error": "custom_note; s5p: s5p_no2=fail",
    }
    updated = merge_s5p_repair_row(
        existing,
        {
            "s5p_no2": None,
            "s5p_co": None,
            "s5p_aer_ai": None,
            "s5p_valid_fraction": None,
            "s5p_errors": {"s5p_no2": "no valid pixels in buffer"},
        },
    )
    assert "custom_note" in updated["error"]
    assert "s5p:" in updated["error"]


@pytest.mark.skipif(not os.environ.get("GEE_PROJECT"), reason="GEE_PROJECT not set")
def test_ee_station_6986_2026_06_05_no_false_5km_no2_when_only_remote_valid():
    """
    Station 6986 on 2026-06-05: many NO2 granules, but no valid pixels inside 5 km buffer.
    Composite must not invent a in-buffer value (None + error), even if wider area has data.
    Set AQI_S5P_TEST_LAT / AQI_S5P_TEST_LON to station coordinates on Colab.
    """
    lat = os.environ.get("AQI_S5P_TEST_LAT")
    lon = os.environ.get("AQI_S5P_TEST_LON")
    if not lat or not lon:
        pytest.skip("Set AQI_S5P_TEST_LAT and AQI_S5P_TEST_LON for station 6986")

    import ee

    from aqi.satellite.ee_init import init_earth_engine
    from aqi.satellite.scalars import _s5p_l3_daily
    from aqi.satellite.s5p_l3 import S5P_NO2_BAND

    cfg = {"earth_engine": {"project_env_var": "GEE_PROJECT"}}
    init_earth_engine(cfg)
    point = ee.Geometry.Point([float(lon), float(lat)])
    buffer_m = 5000.0
    value, vf, err = _s5p_l3_daily(
        "COPERNICUS/S5P/OFFL/L3_NO2",
        S5P_NO2_BAND,
        point,
        buffer_m,
        "2026-06-05",
        max_retries=3,
    )
    assert value is None
    assert vf is None
    assert err == "no valid pixels in buffer"