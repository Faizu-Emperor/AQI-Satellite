"""Load precomputed demo / test samples for the Streamlit app."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from aqi.config import repo_root
from aqi.data.patches import load_patch_npy


def assets_dir() -> Path:
    return repo_root() / "app" / "assets"


def manifest_path() -> Path:
    return assets_dir() / "manifest.json"


def load_manifest() -> dict[str, Any]:
    path = manifest_path()
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run `python scripts/build_app_assets.py` after Stage 12, or use committed demo assets."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def samples_dataframe(manifest: dict[str, Any]) -> pd.DataFrame:
    rows = manifest.get("samples") or []
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def load_sample_patch(sample: dict[str, Any]) -> np.ndarray:
    rel = sample.get("patch_file")
    if not rel:
        raise FileNotFoundError("sample missing patch_file")
    path = assets_dir() / rel
    if not path.is_file():
        raise FileNotFoundError(f"Patch not found: {path}")
    return load_patch_npy(path)


def load_stations_table() -> pd.DataFrame:
    stations_path = repo_root() / "data" / "stations.csv"
    if stations_path.is_file() and stations_path.stat().st_size > 20:
        df = pd.read_csv(stations_path)
        if "lat" in df.columns and len(df) > 0:
            return df
    manifest = load_manifest()
    rows = manifest.get("stations") or []
    if rows:
        return pd.DataFrame(rows)
    df = samples_dataframe(manifest)
    if df.empty:
        return pd.DataFrame(columns=["station_id", "name", "lat", "lon"])
    out = df.groupby("station_id", as_index=False).agg(
        {"station_name": "first", "lat": "first", "lon": "first"}
    )
    out = out.rename(columns={"station_name": "name"})
    return out


def report_figure(name: str) -> Path | None:
    path = repo_root() / "outputs" / "report" / "figures" / name
    return path if path.is_file() else None


def gradcam_images() -> list[Path]:
    folder = repo_root() / "outputs" / "report" / "figures" / "gradcam"
    if not folder.is_dir():
        return []
    return sorted(folder.glob("*.png"))