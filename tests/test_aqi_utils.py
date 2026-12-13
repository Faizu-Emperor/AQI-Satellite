import math

import pytest

from aqi.aqi_utils import (
    AqiCategory,
    CATEGORY_COLORS,
    category_color,
    pm25_to_category,
)


@pytest.mark.parametrize(
    "pm25,expected",
    [
        (0.0, AqiCategory.GOOD.value),
        (30.0, AqiCategory.GOOD.value),
        (30.2, AqiCategory.GOOD.value),
        (30.6, AqiCategory.SATISFACTORY.value),
        (31.0, AqiCategory.SATISFACTORY.value),
        (60.0, AqiCategory.SATISFACTORY.value),
        (60.4, AqiCategory.SATISFACTORY.value),
        (61.0, AqiCategory.MODERATE.value),
        (90.0, AqiCategory.MODERATE.value),
        (90.5, AqiCategory.POOR.value),
        (91.0, AqiCategory.POOR.value),
        (120.0, AqiCategory.POOR.value),
        (120.4, AqiCategory.POOR.value),
        (121.0, AqiCategory.VERY_POOR.value),
        (250.0, AqiCategory.VERY_POOR.value),
        (250.4, AqiCategory.VERY_POOR.value),
        (250.6, AqiCategory.SEVERE.value),
        (500.0, AqiCategory.SEVERE.value),
    ],
)
def test_pm25_to_category_boundaries(pm25, expected):
    assert pm25_to_category(pm25) == expected


def test_pm25_to_category_rejects_negative():
    with pytest.raises(ValueError, match="non-negative"):
        pm25_to_category(-0.1)


def test_pm25_to_category_rejects_nan():
    with pytest.raises(ValueError, match="NaN"):
        pm25_to_category(math.nan)


def test_category_colors_cover_all_categories():
    for cat in AqiCategory:
        assert cat.value in CATEGORY_COLORS
        assert category_color(cat.value).startswith("#")