"""Config-driven ablation input sets."""

from __future__ import annotations

from typing import Any

import pandas as pd

from aqi.data.feature_columns import filter_observed_columns


def expand_with_missing_indicators(frame: pd.DataFrame, base_cols: list[str]) -> list[str]:
    cols: list[str] = []
    for col in base_cols:
        if col in frame.columns:
            cols.append(col)
        miss = f"{col}_missing"
        if miss in frame.columns:
            cols.append(miss)
    return cols


def columns_for_groups(frame: pd.DataFrame, groups: list[str], group_map: dict[str, list[str]], *, include_missing: bool) -> list[str]:
    base: list[str] = []
    for g in groups:
        base.extend(group_map.get(g, []))
    if include_missing:
        cols = expand_with_missing_indicators(frame, base)
    else:
        cols = [c for c in base if c in frame.columns]
    return filter_observed_columns(frame, cols)


def list_ablation_specs(cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    abl = cfg.get("ablations", {})
    return dict(abl.get("runs", {}))


def ablation_jobs(cfg: dict[str, Any], *, smoke_test: bool) -> list[tuple[str, int, int]]:
    abl = cfg.get("ablations", {})
    seeds = list(abl.get("seeds", [42, 7, 123]))
    folds = list(abl.get("strict_folds", [0, 1, 2, 3, 4]))
    specs = list_ablation_specs(cfg)
    if smoke_test:
        return [(next(iter(specs.keys())), folds[0], seeds[0])]
    jobs: list[tuple[str, int, int]] = []
    for ab_id in sorted(specs.keys()):
        for fold in folds:
            for seed in seeds:
                jobs.append((ab_id, int(fold), int(seed)))
    return jobs