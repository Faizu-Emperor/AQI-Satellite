from aqi.weather.blh import aggregate_open_meteo_hourly_blh, load_or_fetch_blh_station


def test_aggregate_open_meteo_hourly_blh_daily_mean():
    times = [
        "2025-12-01T00:00",
        "2025-12-01T12:00",
        "2025-12-02T06:00",
    ]
    values = [100.0, 200.0, 150.0]
    out = aggregate_open_meteo_hourly_blh(times, values)
    assert out["2025-12-01"] == 150.0
    assert out["2025-12-02"] == 150.0


def test_load_or_fetch_blh_skipped_when_fetch_blh_false(tmp_path):
    values, src = load_or_fetch_blh_station(
        1,
        28.6,
        77.2,
        "2025-12-01",
        "2025-12-03",
        {"fetch_blh": False},
        tmp_path,
        None,
        resume=False,
    )
    assert values == {}
    assert src == "skipped"