#!/usr/bin/env python3
"""Build app/assets/manifest.json from strict test predictions (or demo fallback)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aqi.config import load_config  # noqa: E402


def _load_stations_lookup() -> pd.DataFrame:
    path = ROOT / "data" / "stations.csv"
    if not path.is_file() or path.stat().st_size <= 20:
        return pd.DataFrame(columns=["station_id", "name", "lat", "lon"])
    stations = pd.read_csv(path)
    if "id" in stations.columns:
        stations = stations.rename(columns={"id": "station_id"})
    stations["station_id"] = stations["station_id"].astype(str)
    return stations[["station_id", "name", "lat", "lon"]]


def _station_fields(stations: pd.DataFrame, station_id: str, fallback_name: str) -> dict:
    row = stations.loc[stations["station_id"] == str(station_id)]
    if row.empty:
        return {"station_name": fallback_name, "lat": 28.6, "lon": 77.25}
    r = row.iloc[0]
    return {
        "station_name": str(r["name"]) if pd.notna(r["name"]) else fallback_name,
        "lat": float(r["lat"]),
        "lon": float(r["lon"]),
    }


def _demo_samples(assets: Path, stations: pd.DataFrame, n: int = 8) -> list[dict]:
    defaults = [
        {"station_id": "8118", "station_name": "ITO Delhi", "lat": 28.6289, "lon": 77.241},
        {"station_id": "8119", "station_name": "Anand Vihar", "lat": 28.6469, "lon": 77.316},
        {"station_id": "8120", "station_name": "Siri Fort", "lat": 28.5504, "lon": 77.218},
    ]
    rng = np.random.default_rng(42)
    patch_dir = assets / "patches"
    patch_dir.mkdir(parents=True, exist_ok=True)
    samples: list[dict] = []
    for i in range(n):
        st = defaults[i % len(defaults)]
        geo = _station_fields(stations, st["station_id"], st["station_name"])
        if stations.empty:
            geo = {"station_name": st["station_name"], "lat": st["lat"], "lon": st["lon"]}
        date = f"2023-{1 + (i % 12):02d}-{(i % 27) + 1:02d}"
        patch = rng.uniform(0, 0.3, (5, 64, 64)).astype(np.float32)
        patch[0] += rng.uniform(0.2, 0.5)
        fname = f"demo_{i:02d}.npy"
        np.save(patch_dir / fname, patch)
        pm25_true = float(rng.uniform(35, 180))
        pred = pm25_true + float(rng.normal(0, 12))
        samples.append(
            {
                "sample_id": f"demo_{i:02d}",
                "station_id": st["station_id"],
                "station_name": geo["station_name"],
                "lat": geo["lat"],
                "lon": geo["lon"],
                "date": date,
                "pm25_true": round(pm25_true, 2),
                "pred_blend": round(pred, 2),
                "uncertainty": round(abs(float(rng.normal(3, 1.5))), 2),
                "patch_file": f"patches/{fname}",
                "tabular": {
                    "t2m": float(rng.normal(295, 8)),
                    "aod_047": float(rng.uniform(0.2, 0.9)),
                    "cloud_fraction": float(rng.uniform(0.05, 0.6)),
                    "wind_speed": float(rng.uniform(1, 8)),
                },
            }
        )
    return samples


def main() -> None:
    cfg = load_config(ROOT / "configs" / "config.yaml")
    assets = ROOT / "app" / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    pred_path = Path(cfg["paths"]["report_dir"]) / "strict_test_predictions.parquet"
    samples: list[dict] = []
    source = "demo_synthetic"
    stations = _load_stations_lookup()

    if pred_path.is_file():
        from aqi.data.patches import load_patch_npy
        from aqi.ensemble.tabular_models import tabular_feature_cols_for_cfg
        from aqi.data.splits import load_dataset_indexed

        pred = pd.read_parquet(pred_path).head(12)
        frame = load_dataset_indexed(cfg)
        feature_cols = tabular_feature_cols_for_cfg(frame)
        patch_dir = assets / "patches"
        patch_dir.mkdir(parents=True, exist_ok=True)
        for i, (_, row) in enumerate(pred.iterrows()):
            m = frame[(frame["station_id"] == row["station_id"]) & (frame["date"] == row["date"])]
            if m.empty:
                continue
            r = m.iloc[0]
            patch_src = Path(str(r["patch_path"]))
            if not patch_src.is_file():
                continue
            patch = load_patch_npy(patch_src)
            fname = f"sample_{i:02d}.npy"
            np.save(patch_dir / fname, patch)
            sid = str(row["station_id"])
            geo = _station_fields(stations, sid, sid)
            tab = {c: float(r[c]) if c in r.index and pd.notna(r[c]) else float("nan") for c in feature_cols}
            samples.append(
                {
                    "sample_id": f"sample_{i:02d}",
                    "station_id": sid,
                    "station_name": geo["station_name"],
                    "lat": geo["lat"],
                    "lon": geo["lon"],
                    "date": str(row["date"]),
                    "pm25_true": float(row["pm25_true"]),
                    "pred_blend": float(row["pred_blend"]),
                    "uncertainty": float(row.get("uncertainty_pm25", row.get("fusion_seed_std", 0))),
                    "patch_file": f"patches/{fname}",
                    "tabular": tab,
                }
            )
        if samples:
            source = "strict_test_predictions"

    if not samples:
        samples = _demo_samples(assets, stations)

    manifest = {
        "version": 1,
        "source": source,
        "samples": samples,
        "stations": [
            {"station_id": s["station_id"], "name": s["station_name"], "lat": s["lat"], "lon": s["lon"]}
            for s in {x["station_id"]: x for x in samples}.values()
        ],
    }
    (assets / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Wrote", assets / "manifest.json", f"({len(samples)} samples, source={source})")


if __name__ == "__main__":
    main()