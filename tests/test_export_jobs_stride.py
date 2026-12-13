import pandas as pd

from aqi.satellite.jobs import load_export_jobs


def test_day_stride_keeps_every_nth_date_per_station(monkeypatch, tmp_path):
    labels = pd.DataFrame(
        {
            "station_id": [1, 1, 1, 1, 2, 2],
            "date": ["2023-01-01", "2023-01-02", "2023-01-03", "2023-01-04", "2023-01-01", "2023-01-02"],
            "pm25": [10, 20, 30, 40, 50, 60],
        }
    )
    stations = pd.DataFrame({"id": [1, 2], "lat": [28.6, 28.7], "lon": [77.2, 77.3], "name": ["A", "B"]})
    labels.to_csv(tmp_path / "labels.csv", index=False)
    stations.to_csv(tmp_path / "stations.csv", index=False)
    cfg = {
        "paths": {"labels_daily_file": str(tmp_path / "labels.csv"), "stations_file": str(tmp_path / "stations.csv")},
        "satellite": {"day_stride": 2},
        "project": {"default_seed": 42},
    }
    jobs = load_export_jobs(cfg)
    assert len(jobs) == 3
    assert jobs[jobs["station_id"] == 1]["date"].tolist() == ["2023-01-01", "2023-01-03"]
    assert load_export_jobs(cfg)["station_id"].tolist() == jobs["station_id"].tolist()


def test_export_jobs_shuffled_after_stride(monkeypatch, tmp_path):
    labels = pd.DataFrame(
        {
            "station_id": [1, 1, 2, 2],
            "date": ["2023-01-01", "2023-01-02", "2023-01-01", "2023-01-02"],
            "pm25": [10, 20, 30, 40],
        }
    )
    stations = pd.DataFrame({"id": [1, 2], "lat": [28.6, 28.7], "lon": [77.2, 77.3], "name": ["A", "B"]})
    labels.to_csv(tmp_path / "labels.csv", index=False)
    stations.to_csv(tmp_path / "stations.csv", index=False)
    cfg = {
        "paths": {"labels_daily_file": str(tmp_path / "labels.csv"), "stations_file": str(tmp_path / "stations.csv")},
        "satellite": {"day_stride": 1},
        "project": {"default_seed": 42},
    }
    jobs = load_export_jobs(cfg)
    assert jobs["station_id"].tolist() != [1, 1, 2, 2]