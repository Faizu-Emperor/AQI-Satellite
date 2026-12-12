import math

import pandas as pd

from aqi.weather.calendar import add_calendar_columns, relative_humidity_percent, wind_speed_dir


def test_relative_humidity_sane():
    rh = relative_humidity_percent(25.0, 15.0)
    assert 30 < rh < 70


def test_wind_speed_dir():
    speed, s, c = wind_speed_dir(3.0, 4.0)
    assert math.isclose(speed, 5.0)
    assert math.isclose(s**2 + c**2, 1.0, rel_tol=1e-6)


def test_calendar_columns():
    frame = pd.DataFrame({"date": ["2024-10-15", "2024-03-01"]})
    out = add_calendar_columns(frame, stubble_months=[10, 11])
    assert out.loc[0, "stubble_season"] == 1
    assert out.loc[1, "stubble_season"] == 0
    assert "doy_sin" in out.columns and "weekday" in out.columns