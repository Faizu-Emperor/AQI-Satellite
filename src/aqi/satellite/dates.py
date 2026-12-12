"""Date helpers for satellite windows (no Earth Engine dependency)."""

from __future__ import annotations

from datetime import date, timedelta


def date_window(center: date, window_days: int) -> tuple[str, str]:
    start = center - timedelta(days=window_days)
    end = center + timedelta(days=window_days)
    return start.isoformat(), end.isoformat()