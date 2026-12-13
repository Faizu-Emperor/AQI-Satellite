import os

import pytest

from aqi.satellite.s2_bands import resolve_s2_select_bands


def test_resolve_s2_select_bands_with_qa60():
    names = resolve_s2_select_bands(["B4", "B3", "B2"], ["B4", "B3", "B2", "SCL", "QA60"])
    assert names == ["B4", "B3", "B2", "SCL", "QA60"]


def test_resolve_s2_select_bands_without_qa60():
    names = resolve_s2_select_bands(
        ["B4", "B3", "B2", "B8", "B11"],
        ["B4", "B3", "B2", "B8", "B11", "SCL"],
    )
    assert "QA60" not in names
    assert names[-1] == "SCL"


def test_resolve_s2_select_bands_requires_scl():
    with pytest.raises(ValueError, match="SCL"):
        resolve_s2_select_bands(["B4"], ["B4", "B3", "B2"])


@pytest.mark.skipif(not os.environ.get("GEE_PROJECT"), reason="GEE_PROJECT not set")
def test_export_one_station_day_smoke_e2e(monkeypatch, tmp_path):
    """Single station-day through EE (requires auth + labels on Drive paths)."""
    import pandas as pd

    from aqi.satellite.ee_init import init_earth_engine
    from aqi.satellite.export_runner import export_station_day

    labels_path = os.environ.get("AQI_LABELS_DAILY")
    stations_path = os.environ.get("AQI_STATIONS_FILE")
    if not labels_path or not stations_path:
        pytest.skip("Set AQI_LABELS_DAILY and AQI_STATIONS_FILE for EE smoke export")

    cfg = {
        "paths": {
            "drive_root": str(tmp_path / "drive"),
            "patches_subdir": "patches",
            "features_dir": str(tmp_path / "features"),
        },
        "satellite": {
            "composite_window_days": 3,
            "patch_size_px": 128,
            "s2_scale_m": 10,
            "buffer_km_s5p": 5,
            "bands_rgb": ["B4", "B3", "B2"],
            "optional_bands": ["B8", "B11"],
            "sentinel2_collection": "COPERNICUS/S2_SR_HARMONIZED",
            "modis_maiac_collection": "MODIS/061/MCD19A2_GRANULES",
            "s5p_no2_collection": "COPERNICUS/S5P/OFFL/L3_NO2",
            "s5p_co_collection": "COPERNICUS/S5P/OFFL/L3_CO",
            "s5p_aer_ai_collection": "COPERNICUS/S5P/OFFL/L3_AER_AI",
            "s5p_qa_threshold": 0.75,
            "max_retries": 3,
        },
        "earth_engine": {"project_env_var": "GEE_PROJECT"},
    }
    labels = pd.read_csv(labels_path)
    stations = pd.read_csv(stations_path).rename(columns={"id": "station_id"})
    labels["date"] = pd.to_datetime(labels["date"]).dt.date.astype(str)
    row = labels.merge(stations[["station_id", "lat", "lon", "name"]], on="station_id").iloc[0]

    init_earth_engine(cfg)
    paths = {
        "drive_root": tmp_path / "drive",
        "patches_root": tmp_path / "drive" / "patches",
    }
    paths["patches_root"].mkdir(parents=True, exist_ok=True)

    result = export_station_day(
        row,
        cfg,
        paths,
        submit_geotiff_task=False,
        geotiff_specs=[],
        geotiff_lock=__import__("threading").Lock(),
    )
    assert result["status"] == "ok", result.get("error")
    assert (paths["patches_root"] / str(result["station_id"]) / f"{result['date']}.npy").is_file()