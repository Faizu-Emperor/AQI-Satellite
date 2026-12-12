from datetime import date

import pandas as pd

from aqi.labels.archive import (
    archive_file_url,
    archive_gz_to_hourly_frames,
    concat_hourly_frames,
    filter_locations_for_archive,
    parse_archive_datetime,
)


def test_parse_archive_datetime_strips_offset():
    ts = parse_archive_datetime("2023-06-15T14:00:00+05:30")
    assert ts == pd.Timestamp("2023-06-15 14:00:00")


def test_archive_file_url():
    url = archive_file_url(8118, date(2023, 1, 5))
    assert "locationid=8118" in url
    assert "location-8118-20230105.csv.gz" in url


def test_filter_locations_requires_pm25_and_date_overlap():
    loc_ok = {
        "id": 1,
        "datetimeFirst": {"local": "2020-01-01"},
        "datetimeLast": {"local": "2024-12-31"},
    }
    loc_old = {
        "id": 2,
        "datetimeFirst": {"local": "2010-01-01"},
        "datetimeLast": {"local": "2018-12-31"},
    }
    sensors = {
        1: [{"id": 10, "parameter": {"name": "pm25"}}],
        2: [{"id": 11, "parameter": {"name": "pm25"}}],
    }
    out = filter_locations_for_archive(
        [loc_ok, loc_old],
        sensors,
        {"pm25", "pm2.5"},
        pd.Timestamp("2023-01-01"),
        pd.Timestamp("2023-12-31"),
    )
    assert len(out) == 1
    assert int(out[0]["id"]) == 1


def test_archive_gz_to_hourly_frames_from_csv_text(tmp_path):
    import gzip

    csv = (
        "location_id,sensors_id,location,datetime,lat,lon,parameter,units,value\n"
        "1,2,foo,2023-01-01T10:00:00+05:30,28.6,77.2,pm25,µg/m³,42.5\n"
        "1,3,foo,2023-01-01T11:00:00+05:30,28.6,77.2,no2,µg/m³,10.0\n"
    )
    path = tmp_path / "day.csv.gz"
    path.write_bytes(gzip.compress(csv.encode("utf-8")))
    frames = archive_gz_to_hourly_frames(path)
    assert "pm25" in frames
    assert len(frames["pm25"]) == 1
    assert frames["pm25"].iloc[0]["value"] == 42.5


def test_concat_hourly_frames_mixed_tz_naive_and_aware():
    naive = pd.DataFrame(
        {
            "timestamp_local": [pd.Timestamp("2023-01-01 10:00:00")],
            "value": [1.0],
            "date_local": [date(2023, 1, 1)],
        }
    )
    aware = pd.DataFrame(
        {
            "timestamp_local": [pd.Timestamp("2023-01-01 12:00:00", tz="Asia/Kolkata")],
            "value": [2.0],
            "date_local": [date(2023, 1, 1)],
        }
    )
    out = concat_hourly_frames([naive, aware])
    assert len(out) == 2
    assert out["timestamp_local"].iloc[0] == pd.Timestamp("2023-01-01 10:00:00")
    assert out["timestamp_local"].iloc[1] == pd.Timestamp("2023-01-01 12:00:00")
    for ts in out["timestamp_local"]:
        assert pd.Timestamp(ts).tzinfo is None
    assert out["timestamp_local"].is_monotonic_increasing