"""Sentinel-2 band lists (no Earth Engine dependency)."""


def resolve_s2_select_bands(bands: list[str], image_band_names: list[str]) -> list[str]:
    """Reflectance bands + SCL; include QA60 only when present on the scene."""
    if "SCL" not in image_band_names:
        raise ValueError("Sentinel-2 image missing required band SCL")
    selected = list(bands) + ["SCL"]
    if "QA60" in image_band_names:
        selected.append("QA60")
    return list(dict.fromkeys(selected))