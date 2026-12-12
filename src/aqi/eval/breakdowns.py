"""Season and cloud-cover helpers for evaluation breakdowns."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def season_from_month(month: int, season_cfg: dict[str, list[int]]) -> str:
    for name, months in season_cfg.items():
        if int(month) in [int(m) for m in months]:
            return str(name)
    return "other"


def add_breakdown_columns(frame: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    out = frame.copy()
    dates = pd.to_datetime(out["date"])
    out["month"] = dates.dt.month
    season_cfg = cfg.get("evaluation", {}).get(
        "seasons",
        {"winter": [12, 1, 2], "summer": [3, 4, 5, 6], "monsoon": [7, 8, 9, 10, 11]},
    )
    out["season"] = out["month"].map(lambda m: season_from_month(int(m), season_cfg))

    edges = cfg.get("evaluation", {}).get(
        "cloud_cover_bin_edges", [0.0, 0.2, 0.4, 0.6, 0.8, 1.01]
    )
    edges = [float(e) for e in edges]
    cloud = out["cloud_fraction"].astype(float) if "cloud_fraction" in out.columns else pd.Series(np.nan, index=out.index)
    out["cloud_bin"] = pd.cut(cloud, bins=edges, right=False, include_lowest=True).astype(str)
    return out