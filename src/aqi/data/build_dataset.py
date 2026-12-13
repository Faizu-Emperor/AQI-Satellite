"""Merge labels, satellite manifest, and weather into a modeling table."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd


def _normalize_dates(frame: pd.DataFrame, col: str = "date") -> pd.DataFrame:
    out = frame.copy()
    out[col] = pd.to_datetime(out[col]).dt.date.astype(str)
    return out


def load_export_manifest(cfg: dict[str, Any]) -> pd.DataFrame:
    paths = cfg["paths"]
    candidates = [
        Path(paths["features_dir"]) / "export_manifest.csv",
        Path(paths["drive_root"]) / Path(paths.get("export_manifest", "export_manifest.csv")).name,
    ]
    for path in candidates:
        if path.is_file():
            manifest = pd.read_csv(path)
            return _normalize_dates(manifest)
    raise FileNotFoundError(
        "export_manifest.csv not found. Run Stage 2 or copy manifest to data/features/."
    )


def canonical_patch_path(cfg: dict[str, Any], station_id: int, day: str) -> Path:
    paths = cfg["paths"]
    return Path(paths["drive_root"]) / paths.get("patches_subdir", "patches") / str(station_id) / f"{day}.npy"


def add_missing_indicators(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = frame.copy()
    for col in columns:
        if col not in out.columns:
            continue
        out[f"{col}_missing"] = out[col].isna().astype("int8")
    return out


MISSING_INDICATOR_SOURCES = [
    "pm25",
    "no2",
    "aod_047",
    "aod_055",
    "s5p_no2",
    "s5p_co",
    "s5p_aer_ai",
    "s5p_valid_fraction",
    "cloud_fraction",
    "t2m",
    "dewpoint",
    "rh",
    "wind_speed",
    "wind_dir_sin",
    "wind_dir_cos",
    "surface_pressure",
    "precipitation",
    "blh",
]


@dataclass
class DropLog:
    reasons: dict[str, int] = field(default_factory=dict)

    def add(self, reason: str, count: int = 1) -> None:
        self.reasons[reason] = self.reasons.get(reason, 0) + count


@dataclass
class BuildResult:
    dataset: pd.DataFrame
    drop_log: DropLog
    rows_labels: int
    rows_after_join: int


def build_dataset(cfg: dict[str, Any], *, smoke_test: bool = False) -> BuildResult:
    paths = cfg["paths"]
    sat_cfg = cfg["satellite"]
    ds_cfg = cfg.get("dataset", {})
    min_valid = float(ds_cfg.get("min_valid_fraction", sat_cfg.get("min_valid_fraction", 0.5)))
    require_ok = bool(ds_cfg.get("require_export_status_ok", True))
    require_patch = bool(ds_cfg.get("require_patch_exists", True))

    labels = _normalize_dates(pd.read_csv(paths["labels_daily_file"]))
    if smoke_test:
        labels = labels.head(20)
    manifest = load_export_manifest(cfg)
    weather_path = Path(paths["weather_file"])
    if not weather_path.is_file():
        raise FileNotFoundError(f"Weather file missing: {weather_path}. Run Stage 3.")
    weather = _normalize_dates(pd.read_csv(weather_path))

    drop_log = DropLog()
    rows_labels = len(labels)

    merged = labels.merge(
        manifest,
        on=["station_id", "date"],
        how="left",
        suffixes=("", "_manifest"),
    )
    merged = merged.merge(
        weather,
        on=["station_id", "date"],
        how="left",
        suffixes=("", "_wx"),
    )

    rows_after_join = len(merged)

    pm25_na = pd.to_numeric(merged["pm25"], errors="coerce").isna()
    drop_log.add("pm25_label_missing", int(pm25_na.sum()))
    merged = merged.loc[~pm25_na]

    if "patch_path" not in merged.columns:
        merged["patch_path"] = pd.NA

    def resolve_patch(row: pd.Series) -> str:
        day = str(row["date"])[:10]
        sid = int(row["station_id"])
        existing = row.get("patch_path")
        if isinstance(existing, str) and existing.strip():
            return existing
        return str(canonical_patch_path(cfg, sid, day))

    merged["patch_path"] = merged.apply(resolve_patch, axis=1)

    working = merged
    if require_ok:
        status = working.get("status", pd.Series(dtype=str))
        bad_status = ~status.fillna("").isin(["ok", "partial"])
        drop_log.add("export_status_not_ok", int(bad_status.sum()))
        working = working.loc[~bad_status]

    if require_patch:
        missing_patch = ~working["patch_path"].apply(lambda p: Path(p).is_file())
        drop_log.add("patch_file_missing", int(missing_patch.sum()))
        working = working.loc[~missing_patch]

    valid_fraction = pd.to_numeric(working.get("valid_fraction"), errors="coerce")
    low_valid = valid_fraction.fillna(0.0) < min_valid
    drop_log.add("valid_fraction_below_threshold", int(low_valid.sum()))
    working = working.loc[~low_valid]

    dataset = working.reset_index(drop=True)
    dataset = add_missing_indicators(dataset, MISSING_INDICATOR_SOURCES)

    return BuildResult(
        dataset=dataset,
        drop_log=drop_log,
        rows_labels=rows_labels,
        rows_after_join=rows_after_join,
    )