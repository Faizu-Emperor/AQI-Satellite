"""Sentinel-5P OFFL L3 scalar helpers (testable without Earth Engine)."""

from __future__ import annotations

S5P_NO2_BAND = "tropospheric_NO2_column_number_density"
S5P_CO_BAND = "CO_column_number_density"
S5P_AER_AI_BAND = "absorbing_aerosol_index"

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


def parse_mask_valid_fraction(stats: dict | None, mask_band: str = "_valid_mask") -> float | None:
    if not stats or mask_band not in stats or stats[mask_band] is None:
        return None
    return float(stats[mask_band])


def aggregate_s5p_valid_fraction(per_product: list[float | None]) -> float | None:
    valid = [v for v in per_product if v is not None]
    if not valid:
        return None
    return float(sum(valid) / len(valid))