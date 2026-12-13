import pandas as pd

from aqi.satellite.quality_report import build_quality_report


def test_quality_report_counts_partial_and_zero_validity():
    manifest = pd.DataFrame(
        [
            {
                "station_id": 1,
                "date": "2025-12-01",
                "status": "ok",
                "patch_status": "ok",
                "quality_flags": "",
                "patch_path": "",
                "s5p_no2": 1.0,
                "s5p_co": 1.0,
                "s5p_aer_ai": 1.0,
                "valid_fraction": 0.9,
                "cloud_fraction": 0.1,
                "error": "",
            },
            {
                "station_id": 2,
                "date": "2025-12-01",
                "status": "partial",
                "patch_status": "ok",
                "quality_flags": "s5p_missing_all,zero_valid_fraction",
                "patch_path": "/x.npy",
                "s5p_no2": None,
                "s5p_co": None,
                "s5p_aer_ai": None,
                "valid_fraction": 0.0,
                "cloud_fraction": 0.5,
                "error": "s5p: x",
            },
        ]
    )
    summary, meta = build_quality_report(manifest)
    assert meta["ok"] == 1
    assert meta["partial"] == 1
    m = {r["metric"]: r["value"] for _, r in summary.iterrows()}
    assert m["zero_valid_fraction_count"] == 1