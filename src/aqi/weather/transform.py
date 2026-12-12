"""Convert raw ERA5 bands to model weather columns."""

from __future__ import annotations

from typing import Any

from aqi.weather.calendar import kelvin_to_celsius, relative_humidity_percent, wind_speed_dir


def era5_props_to_row(props: dict[str, float], blh: float | None, blh_source: str) -> dict[str, Any]:
    t2m_k = props.get("temperature_2m")
    td_k = props.get("dewpoint_temperature_2m")
    u = props.get("u_component_of_wind_10m")
    v = props.get("v_component_of_wind_10m")
    sp = props.get("surface_pressure")
    precip_m = props.get("total_precipitation_sum")

    t2m_c = kelvin_to_celsius(t2m_k) if t2m_k is not None else None
    td_c = kelvin_to_celsius(td_k) if td_k is not None else None
    rh = relative_humidity_percent(t2m_c, td_c) if t2m_c is not None and td_c is not None else None
    wind_speed, wind_sin, wind_cos = (None, None, None)
    if u is not None and v is not None:
        wind_speed, wind_sin, wind_cos = wind_speed_dir(u, v)

    precip_mm = float(precip_m) * 1000.0 if precip_m is not None else None

    return {
        "t2m": t2m_c,
        "dewpoint": td_c,
        "rh": rh,
        "wind_speed": wind_speed,
        "wind_dir_sin": wind_sin,
        "wind_dir_cos": wind_cos,
        "surface_pressure": sp,
        "precipitation": precip_mm,
        "blh": blh,
        "blh_source": blh_source,
    }