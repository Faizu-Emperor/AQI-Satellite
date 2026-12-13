"""CPCB PM2.5 24-hour category breakpoints and conversions."""

from __future__ import annotations

import math
from enum import Enum
from typing import Final

# CPCB PM2.5 24h breakpoints (µg/m³): Good 0–30, Satisfactory 31–60, Moderate 61–90,
# Poor 91–120, Very Poor 121–250, Severe >250 (251+).
CPCB_PM25_BREAKPOINTS: Final[tuple[tuple[float, float, str], ...]] = (
    (0.0, 30.0, "Good"),
    (31.0, 60.0, "Satisfactory"),
    (61.0, 90.0, "Moderate"),
    (91.0, 120.0, "Poor"),
    (121.0, 250.0, "Very Poor"),
)


class AqiCategory(str, Enum):
    GOOD = "Good"
    SATISFACTORY = "Satisfactory"
    MODERATE = "Moderate"
    POOR = "Poor"
    VERY_POOR = "Very Poor"
    SEVERE = "Severe"

CATEGORY_ORDER: list[str] = [c.value for c in AqiCategory] 

CATEGORY_COLORS: Final[dict[str, str]] = {
    AqiCategory.GOOD.value: "#009966",
    AqiCategory.SATISFACTORY.value: "#99CC00",
    AqiCategory.MODERATE.value: "#FFCC00",
    AqiCategory.POOR.value: "#FF9933",
    AqiCategory.VERY_POOR.value: "#CC0033",
    AqiCategory.SEVERE.value: "#660099",
}


def pm25_to_category(pm25: float) -> str:
    """
    Map PM2.5 concentration (µg/m³, 24h mean) to CPCB category label.

    Raises ValueError for negative or non-finite values.
    Returns None is not in signature — use math isnan check at call site if needed.
    """
    if pm25 is None:
        raise ValueError("pm25 must be a number")
    if isinstance(pm25, float) and math.isnan(pm25):
        raise ValueError("pm25 must not be NaN")
    value = float(pm25)
    if value < 0:
        raise ValueError(f"pm25 must be non-negative, got {value}")
    rounded = math.floor(value + 0.5)
    if rounded <= 30:
        return AqiCategory.GOOD.value
    if rounded <= 60:
        return AqiCategory.SATISFACTORY.value
    if rounded <= 90:
        return AqiCategory.MODERATE.value
    if rounded <= 120:
        return AqiCategory.POOR.value
    if rounded <= 250:
        return AqiCategory.VERY_POOR.value
    return AqiCategory.SEVERE.value


def category_color(category: str) -> str:
    """Hex colour for CPCB-style AQI badge."""
    if category not in CATEGORY_COLORS:
        raise KeyError(f"Unknown category: {category!r}")
    return CATEGORY_COLORS[category]


def breakpoints_from_config(cpcb_cfg: dict) -> tuple[tuple[float, float, str], ...]:
    """Optional helper to read breakpoints from config.yaml cpcb section."""
    bp = cpcb_cfg.get("breakpoints_ug_m3", {})
    severe_min = float(cpcb_cfg.get("severe_min", 251))
    rows: list[tuple[float, float, str]] = []
    mapping = [
        ("good", "Good"),
        ("satisfactory", "Satisfactory"),
        ("moderate", "Moderate"),
        ("poor", "Poor"),
        ("very_poor", "Very Poor"),
    ]
    for key, label in mapping:
        pair = bp.get(key)
        if pair and len(pair) == 2:
            rows.append((float(pair[0]), float(pair[1]), label))
    if rows:
        return tuple(rows)
    return CPCB_PM25_BREAKPOINTS