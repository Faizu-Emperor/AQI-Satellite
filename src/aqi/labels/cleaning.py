"""Hourly cleaning, flatline rejection, and daily aggregation."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import pandas as pd

from aqi.labels.timestamps import normalize_hourly_timestamps, to_naive_local_timestamp


def hourly_records_to_frame(
    records: Iterable[dict],
    *,
    drop_flagged: bool = True,
) -> pd.DataFrame:
    rows: list[dict] = []
    for rec in records:
        value = rec.get("value")
        if value is None:
            continue
        period = rec.get("period") or {}
        dt_from = (period.get("datetimeFrom") or {}).get("local") or (period.get("datetimeFrom") or {}).get(
            "utc"
        )
        if not dt_from:
            continue
        flag_info = rec.get("flagInfo") or {}
        if drop_flagged and flag_info.get("hasFlags"):
            continue
        rows.append(
            {
                "timestamp_local": to_naive_local_timestamp(dt_from),
                "value": float(value),
            }
        )
    if not rows:
        return pd.DataFrame(columns=["timestamp_local", "value", "date_local"])
    frame = normalize_hourly_timestamps(pd.DataFrame(rows)).sort_values("timestamp_local")
    return frame


def clean_hourly_values(
    frame: pd.DataFrame,
    *,
    max_value: float,
    drop_negative: bool = True,
) -> pd.DataFrame:
    if frame.empty:
        return frame
    out = frame.copy()
    mask = np.isfinite(out["value"])
    if drop_negative:
        mask &= out["value"] >= 0
    mask &= out["value"] <= max_value
    return out.loc[mask]


def drop_flatline_hours(frame: pd.DataFrame, min_run_hours: int) -> pd.DataFrame:
    """
    Remove hours that belong to a constant-value run of at least `min_run_hours`.

    Sensor stuck outputs are excluded before daily averaging.
    """
    if frame.empty or min_run_hours <= 1:
        return frame
    out = frame.sort_values("timestamp_local").reset_index(drop=True)
    keep = np.ones(len(out), dtype=bool)
    values = out["value"].to_numpy()
    run_start = 0
    for i in range(1, len(values) + 1):
        at_end = i == len(values)
        value_changed = not at_end and not math.isclose(values[i], values[run_start], rel_tol=0.0, abs_tol=1e-9)
        if at_end or value_changed:
            run_len = i - run_start
            if run_len >= min_run_hours:
                keep[run_start:i] = False
            run_start = i
    return out.loc[keep]


def aggregate_daily(
    frame: pd.DataFrame,
    *,
    min_hours: int,
) -> pd.DataFrame:
    """Daily mean when at least `min_hours` valid hourly points remain for that day."""
    if frame.empty:
        return pd.DataFrame(columns=["date", "value", "n_hours"])
    grouped = frame.groupby("date_local", as_index=False).agg(
        value=("value", "mean"),
        n_hours=("value", "count"),
    )
    grouped = grouped[grouped["n_hours"] >= min_hours]
    grouped = grouped.rename(columns={"date_local": "date"})
    grouped["date"] = pd.to_datetime(grouped["date"])
    return grouped.reset_index(drop=True)