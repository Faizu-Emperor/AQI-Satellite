"""Normalize OpenAQ datetimes to tz-naive local wall time."""

from __future__ import annotations

import re
from typing import Any

import pandas as pd


def to_naive_local_timestamp(value: Any) -> pd.Timestamp:
    """Parse API/archive datetimes; drop offset; never return tz-aware."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        raise ValueError("missing datetime")
    if isinstance(value, pd.Timestamp):
        ts = value
        if ts.tzinfo is not None:
            return pd.Timestamp(
                ts.year,
                ts.month,
                ts.day,
                ts.hour,
                ts.minute,
                ts.second,
                ts.microsecond,
            )
        return ts

    text = str(value).strip()
    if "T" in text and len(text) >= 19:
        base = text[:19]
        ts = pd.to_datetime(base, utc=False)
    else:
        text = re.sub(r"[+-]\d{2}:\d{2}$", "", text)
        if text.endswith("Z"):
            text = text[:-1]
        ts = pd.to_datetime(text, utc=False)
    if isinstance(ts, pd.Timestamp) and ts.tzinfo is not None:
        return to_naive_local_timestamp(ts)
    return pd.Timestamp(ts)


def normalize_hourly_timestamps(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or "timestamp_local" not in frame.columns:
        return frame
    out = frame.copy()
    out["timestamp_local"] = out["timestamp_local"].map(to_naive_local_timestamp)
    out["date_local"] = out["timestamp_local"].map(lambda t: pd.Timestamp(t).date())
    return out