"""Export job list from labels + stations (no Earth Engine import)."""

from __future__ import annotations

from typing import Any

import pandas as pd


def load_export_jobs(cfg: dict[str, Any]) -> pd.DataFrame:
    labels = pd.read_csv(cfg["paths"]["labels_daily_file"])
    stations = pd.read_csv(cfg["paths"]["stations_file"])
    labels["date"] = pd.to_datetime(labels["date"]).dt.date.astype(str)
    stations = stations.rename(columns={"id": "station_id"})
    jobs = labels.merge(stations[["station_id", "lat", "lon", "name"]], on="station_id", how="inner")
    jobs = jobs.sort_values(["station_id", "date"]).reset_index(drop=True)
    stride = int(cfg.get("satellite", {}).get("day_stride", 1))
    if stride > 1:
        parts = [g.iloc[::stride] for _, g in jobs.groupby("station_id", sort=False)]
        jobs = pd.concat(parts, ignore_index=True)
    seed = int(cfg.get("project", {}).get("default_seed", 42))
    jobs = jobs.sample(frac=1, random_state=seed).reset_index(drop=True)
    return jobs