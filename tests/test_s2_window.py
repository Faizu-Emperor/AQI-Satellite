from datetime import date

from aqi.satellite.dates import date_window


def test_date_window_symmetric():
    start, end = date_window(date(2024, 6, 15), 3)
    assert start == "2024-06-12"
    assert end == "2024-06-18"