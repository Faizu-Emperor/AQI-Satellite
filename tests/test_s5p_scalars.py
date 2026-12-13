from pathlib import Path

import pytest

from aqi.satellite.s5p_l3 import (
    S5P_AER_AI_BAND,
    S5P_CO_BAND,
    S5P_NO2_BAND,
    S5P_PRODUCT_SPECS,
    S5P_VALID_MASK_BAND,
    aggregate_s5p_valid_fraction,
    parse_mask_valid_fraction,
    parse_reduce_mean,
    resolve_data_band,
)


def test_scalars_module_never_selects_qa_value():
    text = Path("src/aqi/satellite/scalars.py").read_text(encoding="utf-8")
    assert 'select("qa_value"' not in text
    assert "qa_band" not in text
    assert "_valid_mask" not in text
    assert S5P_VALID_MASK_BAND == "valid_mask"


def test_s5p_product_specs_match_l3_bands():
    bands = {spec[2] for spec in S5P_PRODUCT_SPECS}
    assert S5P_NO2_BAND in bands
    assert S5P_CO_BAND in bands
    assert S5P_AER_AI_BAND in bands


def test_resolve_data_band_missing_returns_none():
    assert resolve_data_band(["B4", "SCL"], S5P_NO2_BAND) is None


def test_parse_reduce_mean_handles_null_stats():
    assert parse_reduce_mean(None, S5P_NO2_BAND) is None
    assert parse_reduce_mean({S5P_NO2_BAND: None}, S5P_NO2_BAND) is None
    assert parse_reduce_mean({S5P_NO2_BAND: 1.5e-4}, S5P_NO2_BAND) == 1.5e-4


def test_parse_mask_valid_fraction_from_native_mask_stats():
    assert parse_mask_valid_fraction({S5P_VALID_MASK_BAND: 0.42}) == 0.42
    assert parse_mask_valid_fraction({}) is None


def test_aggregate_s5p_valid_fraction():
    assert aggregate_s5p_valid_fraction([0.5, None, 1.0]) == 0.75
    assert aggregate_s5p_valid_fraction([None, None]) is None


@pytest.mark.parametrize(
    "result_key,cfg_key,band",
    S5P_PRODUCT_SPECS,
)
def test_each_s5p_product_defined(result_key, cfg_key, band):
    assert result_key.startswith("s5p_")
    assert cfg_key.endswith("_collection")
    assert band