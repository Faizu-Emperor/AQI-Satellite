"""Calendar features from dates."""

from __future__ import annotations

import math

import pandas as pd


def add_calendar_columns(
    frame: pd.DataFrame,
    *,
    date_col: str = "date",
    stubble_months: list[int] | None = None,
) -> pd.DataFrame:
    out = frame.copy()
    dates = pd.to_datetime(out[date_col])
    doy = dates.dt.dayofyear
    out["doy_sin"] = (2 * math.pi * doy / 365.25).apply(math.sin)
    out["doy_cos"] = (2 * math.pi * doy / 365.25).apply(math.cos)
    out["weekday"] = dates.dt.weekday
    out["month"] = dates.dt.month
    months = stubble_months or [10, 11]
    out["stubble_season"] = dates.dt.month.isin(months).astype(int)
    return out


def relative_humidity_percent(t2m_c: float, dewpoint_c: float) -> float:
    """Magnus formula RH from temperature and dewpoint (°C)."""
    import math

    es_t = 6.112 * math.exp((17.67 * t2m_c) / (t2m_c + 243.5))
    es_d = 6.112 * math.exp((17.67 * dewpoint_c) / (dewpoint_c + 243.5))
    return float(100.0 * es_d / es_t) if es_t else float("nan")


def wind_speed_dir(u: float, v: float) -> tuple[float, float, float]:
    import math

    speed = math.hypot(u, v)
    angle = math.atan2(u, v)
    return speed, math.sin(angle), math.cos(angle)


def kelvin_to_celsius(k: float) -> float:
    return float(k) - 273.15