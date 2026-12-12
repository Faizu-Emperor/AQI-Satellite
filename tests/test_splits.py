import pandas as pd

from aqi.data.splits import (
    date_overlap,
    make_random_reference_split,
    make_strict_folds,
    make_temporal_split,
    station_overlap,
)


def _synthetic_frame() -> pd.DataFrame:
    rows = []
    stations = [1, 2, 3, 4, 5, 6]
    dates = [f"2024-01-{d:02d}" for d in range(1, 11)]
    idx = 0
    for sid in stations:
        for day in dates:
            rows.append({"station_id": sid, "date": day, "pm25": 50.0})
            idx += 1
    return pd.DataFrame(rows).reset_index(drop=True)


def _cfg():
    return {
        "project": {"default_seed": 42},
        "splits": {
            "strict_n_folds": 5,
            "temporal_test_fraction": 0.2,
            "random_split_fraction_test": 0.2,
            "random_split_reference_only": True,
            "val_fraction_from_train": 0.15,
        },
    }


def test_strict_zero_station_overlap():
    frame = _synthetic_frame()
    folds = make_strict_folds(frame, _cfg())
    assert len(folds) == 5
    for fold in folds:
        overlap = station_overlap(fold["train_idx"], fold["val_idx"], fold["test_idx"], frame)
        assert overlap == set(), f"station leak fold {fold['fold']}: {overlap}"


def test_temporal_zero_date_overlap():
    frame = _synthetic_frame()
    temporal = make_temporal_split(frame, _cfg())
    overlap = date_overlap(temporal["train_idx"], temporal["val_idx"], temporal["test_idx"], frame)
    assert overlap == set(), f"date leak: {overlap}"
    test_dates = set(frame.iloc[temporal["test_idx"]]["date"])
    train_dates = set(frame.iloc[temporal["train_idx"]]["date"])
    assert test_dates.isdisjoint(train_dates)


def test_random_reference_flag():
    frame = _synthetic_frame()
    random_ref = make_random_reference_split(frame, _cfg())
    assert random_ref["reference_only"] is True
    assert len(random_ref["test_idx"]) > 0