"""Train/val/test split protocols (Stage 5)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, train_test_split


def load_dataset_indexed(cfg: dict[str, Any]) -> pd.DataFrame:
    path = Path(cfg["paths"]["dataset_parquet"])
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}. Run Stage 4 first.")
    frame = pd.read_parquet(path)
    frame = frame.reset_index(drop=True)
    frame["date"] = pd.to_datetime(frame["date"]).dt.date.astype(str)
    return frame


def carve_validation(train_indices: np.ndarray, val_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Hold out validation rows from the training pool only."""
    train_indices = np.asarray(train_indices, dtype=int)
    if len(train_indices) == 0:
        return train_indices, np.array([], dtype=int)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(train_indices)
    n_val = max(1, int(round(len(perm) * val_fraction))) if len(perm) > 1 else 0
    if n_val == 0:
        return perm, np.array([], dtype=int)
    val_idx = perm[:n_val]
    new_train = perm[n_val:]
    return new_train, val_idx


def make_strict_folds(frame: pd.DataFrame, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    split_cfg = cfg["splits"]
    n_folds = int(split_cfg.get("strict_n_folds", 5))
    val_fraction = float(split_cfg.get("val_fraction_from_train", 0.15))
    seed = int(cfg.get("project", {}).get("default_seed", 42))

    gkf = GroupKFold(n_splits=n_folds)
    groups = frame["station_id"].values
    folds: list[dict[str, Any]] = []

    for fold_id, (train_pool, test_idx) in enumerate(gkf.split(frame, groups=groups)):
        train_idx, val_idx = carve_validation(train_pool, val_fraction, seed + fold_id)
        test_stations = sorted(frame.iloc[test_idx]["station_id"].unique().tolist())
        folds.append(
            {
                "protocol": "leave_station_out",
                "fold": fold_id,
                "reference_only": False,
                "train_idx": train_idx.astype(int).tolist(),
                "val_idx": val_idx.astype(int).tolist(),
                "test_idx": np.asarray(test_idx, dtype=int).tolist(),
                "test_station_ids": test_stations,
            }
        )
    return folds


def make_temporal_split(frame: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    split_cfg = cfg["splits"]
    test_fraction = float(split_cfg.get("temporal_test_fraction", 0.2))
    val_fraction = float(split_cfg.get("val_fraction_from_train", 0.15))
    seed = int(cfg.get("project", {}).get("default_seed", 42))

    dates = sorted(frame["date"].unique())
    n_test_dates = max(1, int(round(len(dates) * test_fraction)))
    test_dates = set(dates[-n_test_dates:])
    train_dates = set(dates[:-n_test_dates])

    test_idx = frame.index[frame["date"].isin(test_dates)].to_numpy(dtype=int)
    train_pool = frame.index[frame["date"].isin(train_dates)].to_numpy(dtype=int)
    train_idx, val_idx = carve_validation(train_pool, val_fraction, seed)

    return {
        "protocol": "temporal_holdout",
        "reference_only": False,
        "train_idx": train_idx.astype(int).tolist(),
        "val_idx": val_idx.astype(int).tolist(),
        "test_idx": test_idx.tolist(),
        "train_dates": sorted(train_dates),
        "test_dates": sorted(test_dates),
    }


def make_random_reference_split(frame: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    split_cfg = cfg["splits"]
    test_fraction = float(split_cfg.get("random_split_fraction_test", 0.2))
    val_fraction = float(split_cfg.get("val_fraction_from_train", 0.15))
    seed = int(cfg.get("project", {}).get("default_seed", 42))

    indices = frame.index.to_numpy(dtype=int)
    train_pool, test_idx = train_test_split(
        indices,
        test_size=test_fraction,
        random_state=seed,
        shuffle=True,
    )
    train_idx, val_idx = carve_validation(train_pool, val_fraction, seed + 1)

    return {
        "protocol": "random_reference",
        "reference_only": bool(split_cfg.get("random_split_reference_only", True)),
        "train_idx": train_idx.astype(int).tolist(),
        "val_idx": val_idx.astype(int).tolist(),
        "test_idx": np.asarray(test_idx, dtype=int).tolist(),
    }


def save_splits(
    splits_dir: Path,
    strict_folds: list[dict[str, Any]],
    temporal: dict[str, Any],
    random_ref: dict[str, Any],
) -> None:
    splits_dir.mkdir(parents=True, exist_ok=True)
    for fold in strict_folds:
        path = splits_dir / f"strict_fold_{fold['fold']}.json"
        path.write_text(json.dumps(fold, indent=2), encoding="utf-8")
    (splits_dir / "temporal_holdout.json").write_text(json.dumps(temporal, indent=2), encoding="utf-8")
    (splits_dir / "random_reference.json").write_text(json.dumps(random_ref, indent=2), encoding="utf-8")
    meta = {
        "strict_folds": len(strict_folds),
        "files": {
            "strict": [f"strict_fold_{i}.json" for i in range(len(strict_folds))],
            "temporal": "temporal_holdout.json",
            "random": "random_reference.json",
        },
    }
    (splits_dir / "splits_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def station_overlap(train_idx: list[int], val_idx: list[int], test_idx: list[int], frame: pd.DataFrame) -> set[int]:
    train_s = set(frame.iloc[train_idx]["station_id"].unique())
    val_s = set(frame.iloc[val_idx]["station_id"].unique()) if val_idx else set()
    test_s = set(frame.iloc[test_idx]["station_id"].unique())
    return test_s & (train_s | val_s)


def date_overlap(train_idx: list[int], val_idx: list[int], test_idx: list[int], frame: pd.DataFrame) -> set[str]:
    train_d = set(frame.iloc[train_idx]["date"].unique())
    val_d = set(frame.iloc[val_idx]["date"].unique()) if val_idx else set()
    test_d = set(frame.iloc[test_idx]["date"].unique())
    return test_d & (train_d | val_d)


def load_split_payload(splits_dir: Path, protocol: str, fold: int | None = None) -> dict[str, Any]:
    if protocol == "leave_station_out":
        if fold is None:
            raise ValueError("fold required for leave_station_out")
        path = splits_dir / f"strict_fold_{fold}.json"
    elif protocol == "temporal_holdout":
        path = splits_dir / "temporal_holdout.json"
    else:
        raise ValueError(f"Unknown protocol {protocol}")
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def build_all_splits(cfg: dict[str, Any]) -> tuple[pd.DataFrame, list[dict], dict, dict]:
    frame = load_dataset_indexed(cfg)
    strict = make_strict_folds(frame, cfg)
    temporal = make_temporal_split(frame, cfg)
    random_ref = make_random_reference_split(frame, cfg)
    return frame, strict, temporal, random_ref