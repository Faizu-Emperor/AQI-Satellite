from datetime import date

from aqi.data.openaq_client import OpenAQError
from aqi.labels.fetch_openaq import fetch_labels_openaq, split_days_for_api_windows


def test_split_days_for_api_windows_max_31_day_span():
    days = [date(2025, 12, 1) + __import__("datetime").timedelta(days=i) for i in range(45)]
    chunks = split_days_for_api_windows(days, max_inclusive_span=31)
    assert sum(len(c) for c in chunks) == 45
    for chunk in chunks:
        assert (chunk[-1] - chunk[0]).days < 31


def _api_hour(local: str, value: float) -> dict:
    return {"period": {"datetimeFrom": {"local": local}}, "value": value}


def test_fetch_continues_when_one_sensor_api_fallback_fails(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAQ_API_KEY", "test-key")

    loc_ok = {
        "id": 101,
        "name": "Station A",
        "coordinates": {"latitude": 28.6, "longitude": 77.2},
        "sensors": [{"id": 1001, "parameter": {"name": "pm25"}}],
    }
    loc_fail = {
        "id": 102,
        "name": "Station B",
        "coordinates": {"latitude": 28.61, "longitude": 77.21},
        "sensors": [{"id": 1002, "parameter": {"name": "pm25"}}],
    }

    class FakeClient:
        def __init__(self, **kwargs: object) -> None:
            pass

        def locations_in_bbox(self, **kwargs: object) -> list[dict]:
            return [loc_ok, loc_fail]

    def fake_api_hours(client, sensor_id: int, days: list[date]) -> list[dict]:
        if sensor_id == 1002:
            raise OpenAQError("OpenAQ HTTP 500 for /v3/sensors/1002/hours")
        return [
            _api_hour(f"2025-12-01T{h:02d}:00:00", 30.0 + h * 0.1)
            for h in range(20)
        ]

    monkeypatch.setattr("aqi.labels.fetch_openaq.OpenAQClient", FakeClient)
    monkeypatch.setattr("aqi.labels.fetch_openaq._api_hours_for_dates", fake_api_hours)

    cfg = {
        "paths": {"labels_dir": str(tmp_path / "labels")},
        "region": {"bbox": {"west": 76.8, "south": 28.4, "east": 77.6, "north": 28.9}},
        "dates": {"start": "2025-12-01", "end": "2025-12-03"},
        "openaq": {
            "source": "api",
            "api_fallback": True,
            "base_url": "https://api.openaq.org/v3",
            "iso": "IN",
            "pollutant_aliases": {"pm25": ["pm25"], "no2": ["no2"]},
            "pm25_max_ug_m3": 1000,
            "no2_max_ug_m3": 2000,
            "flatline_min_run_hours": 12,
            "min_valid_hours_per_day": 18,
        },
        "labels": {
            "require_min_hours": 18,
            "drop_negative": True,
            "drop_flagged_hours": True,
        },
        "secrets": {"openaq_api_key_env_var": "OPENAQ_API_KEY"},
    }

    stations, labels, stats = fetch_labels_openaq(cfg, resume=False)

    assert stats["api_fallback_failed"] == 1
    assert set(stations["id"].tolist()) == {101}
    assert not labels.empty
    assert (labels["station_id"] == 101).all()


def test_api_fallback_false_skips_hourly_api(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAQ_API_KEY", "test-key")
    api_calls: list[int] = []

    loc = {
        "id": 101,
        "name": "Station A",
        "coordinates": {"latitude": 28.6, "longitude": 77.2},
        "sensors": [{"id": 1001, "parameter": {"name": "pm25"}}],
    }

    class FakeClient:
        def __init__(self, **kwargs: object) -> None:
            pass

        def locations_in_bbox(self, **kwargs: object) -> list[dict]:
            return [loc]

    def fake_api_hours(client, sensor_id: int, days: list[date]) -> list[dict]:
        api_calls.append(sensor_id)
        return []

    monkeypatch.setattr("aqi.labels.fetch_openaq.OpenAQClient", FakeClient)
    monkeypatch.setattr("aqi.labels.fetch_openaq._api_hours_for_dates", fake_api_hours)
    monkeypatch.setattr("aqi.labels.fetch_openaq.fetch_archive_hourly", lambda *a, **k: ({}, {}, {}))

    cfg = {
        "paths": {"labels_dir": str(tmp_path / "labels")},
        "region": {"bbox": {"west": 76.8, "south": 28.4, "east": 77.6, "north": 28.9}},
        "dates": {"start": "2025-12-01", "end": "2025-12-03"},
        "openaq": {
            "source": "archive",
            "api_fallback": False,
            "base_url": "https://api.openaq.org/v3",
            "iso": "IN",
            "pollutant_aliases": {"pm25": ["pm25"], "no2": ["no2"]},
        },
        "labels": {"require_min_hours": 18, "drop_negative": True, "drop_flagged_hours": True},
        "secrets": {"openaq_api_key_env_var": "OPENAQ_API_KEY"},
    }

    fetch_labels_openaq(cfg, resume=False)
    assert api_calls == []


def test_max_locations_keeps_lowest_ids_first(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAQ_API_KEY", "test-key")

    def make_loc(i: int) -> dict:
        return {
            "id": i,
            "name": f"S{i}",
            "coordinates": {"latitude": 28.6, "longitude": 77.2},
            "sensors": [{"id": i * 10, "parameter": {"name": "pm25"}}],
            "datetimeFirst": {"local": "2020-01-01"},
            "datetimeLast": {"local": "2030-01-01"},
        }

    class FakeClient:
        def __init__(self, **kwargs: object) -> None:
            pass

        def locations_in_bbox(self, **kwargs: object) -> list[dict]:
            return [make_loc(i) for i in (300, 100, 200)]

    monkeypatch.setattr("aqi.labels.fetch_openaq.OpenAQClient", FakeClient)
    monkeypatch.setattr("aqi.labels.fetch_openaq.fetch_archive_hourly", lambda *a, **k: ({}, {}, {}))

    cfg = {
        "paths": {"labels_dir": str(tmp_path / "labels")},
        "region": {"bbox": {"west": 76.8, "south": 28.4, "east": 77.6, "north": 28.9}},
        "dates": {"start": "2025-12-01", "end": "2025-12-03"},
        "openaq": {
            "source": "archive",
            "api_fallback": False,
            "max_locations": 2,
            "base_url": "https://api.openaq.org/v3",
            "iso": "IN",
            "pollutant_aliases": {"pm25": ["pm25"], "no2": ["no2"]},
        },
        "labels": {"require_min_hours": 18, "drop_negative": True, "drop_flagged_hours": True},
        "secrets": {"openaq_api_key_env_var": "OPENAQ_API_KEY"},
    }

    _, _, stats = fetch_labels_openaq(cfg, resume=False)
    assert stats["locations_after_pm25_date_filter"] == 2
    assert sorted((tmp_path / "labels" / "cache" / "daily").glob("*.parquet"))[0].stem == "100"