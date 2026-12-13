import pandas as pd

from aqi.ablations.definitions import columns_for_groups


def test_columns_for_groups_includes_missing():
    frame = pd.DataFrame(
        {
            "t2m": [1.0, 2.0],
            "t2m_missing": [0, 1],
            "doy_sin": [0.1, 0.2],
        }
    )
    group_map = {"weather": ["t2m"], "calendar": ["doy_sin"]}
    cols = columns_for_groups(frame, ["weather", "calendar"], group_map, include_missing=True)
    assert "t2m" in cols and "t2m_missing" in cols and "doy_sin" in cols