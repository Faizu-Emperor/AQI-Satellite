"""Sentinel-5P OFFL L3 scalar helpers (testable without Earth Engine)."""

from __future__ import annotations

S5P_NO2_BAND = "tropospheric_NO2_column_number_density"
S5P_CO_BAND = "CO_column_number_density"
S5P_AER_AI_BAND = "absorbing_aerosol_index"

# Earth Engine band names must match [a-zA-Z_][a-zA-Z0-9_]* (no leading underscore).
S5P_VALID_MASK_BAND = "valid_mask"

S5P_SCALAR_KEYS = ("s5p_no2", "s5p_co", "s5p_aer_ai")

S5P_PRODUCT_SPECS: list[tuple[str, str, str]] = [
    ("s5p_no2", "s5p_no2_collection", S5P_NO2_BAND),
    ("s5p_co", "s5p_co_collection", S5P_CO_BAND),
    ("s5p_aer_ai", "s5p_aer_ai_collection", S5P_AER_AI_BAND),
]


def resolve_data_band(available_band_names: list[str], preferred: str) -> str | None:
    if preferred in available_band_names:
        return preferred
    return None


def parse_reduce_mean(stats: dict | None, band: str) -> float | None:
    if not stats or band not in stats or stats[band] is None:
        return None
    return float(stats[band])


def parse_mask_valid_fraction(
    stats: dict | None,
    mask_band: str = S5P_VALID_MASK_BAND,
) -> float | None:
    if not stats or mask_band not in stats or stats[mask_band] is None:
        return None
    return float(stats[mask_band])


def finalize_s5p_daily_scalar(
    value: float | None,
    valid_fraction: float | None,
) -> tuple[float | None, float | None, str | None]:
    """
    After reduceRegion on the composite mask: no scalar without valid pixels in buffer.
    """
    if valid_fraction is None or valid_fraction <= 0.0:
        return None, None, "no valid pixels in buffer"
    if value is None:
        return None, valid_fraction, "no valid pixels in buffer"
    return value, valid_fraction, None


def aggregate_s5p_valid_fraction(per_product: list[float | None]) -> float | None:
    valid = [v for v in per_product if v is not None]
    if not valid:
        return None
    return float(sum(valid) / len(valid))


def _s5p_scalar_missing(v: object) -> bool:
    import math

    if v is None:
        return True
    try:
        if isinstance(v, float) and math.isnan(v):
            return True
    except TypeError:
        pass
    return False


def s5p_scalar_present(value: object) -> bool:
    """True when the scalar is a usable numeric observation (not None/NaN)."""
    return not _s5p_scalar_missing(value)


def s5p_values_missing(no2: object, co: object, aer: object) -> bool:
    """True when all three S5P scalars are absent (None/NaN)."""
    return _s5p_scalar_missing(no2) and _s5p_scalar_missing(co) and _s5p_scalar_missing(aer)