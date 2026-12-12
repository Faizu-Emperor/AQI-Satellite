import pandas as pd

from aqi.satellite.manifest import acceptance_summary, completed_keys, upsert_row


def test_upsert_and_completed_keys():
    manifest = upsert_row(
        pd.DataFrame(),
        {"station_id": 1, "date": "2024-01-01", "status": "ok", "patch_path": "/x.npy"},
    )
    manifest = upsert_row(
        manifest,
        {"station_id": 1, "date": "2024-01-01", "status": "failed", "patch_path": ""},
    )
    assert len(manifest) == 1
    assert manifest.iloc[0]["status"] == "failed"
    assert completed_keys(manifest) == set()


def test_acceptance_summary_merge():
    jobs = pd.DataFrame({"station_id": [1, 2], "date": ["2024-01-01", "2024-01-02"]})
    manifest = pd.DataFrame(
        [
            {"station_id": 1, "date": "2024-01-01", "status": "ok"},
            {"station_id": 2, "date": "2024-01-02", "status": "failed"},
        ]
    )
    summary = acceptance_summary(manifest, jobs)
    assert summary["requested"] == 2
    assert summary["ok"] == 1
    assert summary["success_rate"] == 0.5