import pandas as pd

from aqi.labels.cleaning import aggregate_daily, clean_hourly_values, drop_flatline_hours


def _hourly(values: list[float], start: str = "2024-01-01") -> pd.DataFrame:
    ts = pd.date_range(start, periods=len(values), freq="h")
    frame = pd.DataFrame({"timestamp_local": ts, "value": values})
    frame["date_local"] = frame["timestamp_local"].dt.date
    return frame


def test_aggregate_daily_requires_min_hours():
    frame = _hourly([10.0] * 17)
    daily = aggregate_daily(frame, min_hours=18)
    assert daily.empty
    frame = _hourly([10.0] * 18)
    daily = aggregate_daily(frame, min_hours=18)
    assert len(daily) == 1
    assert daily.iloc[0]["n_hours"] == 18
    assert daily.iloc[0]["value"] == 10.0


def test_clean_hourly_drops_invalid():
    frame = _hourly([-1, 0, 50, 2000])
    cleaned = clean_hourly_values(frame, max_value=1000, drop_negative=True)
    assert cleaned["value"].tolist() == [0, 50]


def test_drop_flatline_hours():
    values = [12.0] * 24
    frame = _hourly(values)
    trimmed = drop_flatline_hours(frame, min_run_hours=12)
    assert trimmed.empty