import pandas as pd

from aqi.data.build_dataset import add_missing_indicators


def test_missing_indicators_binary():
    frame = pd.DataFrame({"t2m": [1.0, None], "aod_047": [0.1, 0.2]})
    out = add_missing_indicators(frame, ["t2m", "aod_047"])
    assert out["t2m_missing"].tolist() == [0, 1]
    assert out["aod_047_missing"].tolist() == [0, 0]