"""Load and resolve paths from configs/config.yaml."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]


def repo_root() -> Path:
    return _REPO_ROOT


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    path = Path(config_path) if config_path else _REPO_ROOT / "configs" / "config.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"Config not found: {path}")
    with path.open(encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f)
    return _resolve_paths(cfg)


def _resolve_paths(cfg: dict[str, Any]) -> dict[str, Any]:
    """Turn repo-relative path keys into absolute paths under repo root."""
    paths = cfg.get("paths", {})
    resolved = dict(paths)
    relative_keys = (
        "data_dir",
        "labels_dir",
        "features_dir",
        "splits_dir",
        "stations_file",
        "labels_daily_file",
        "weather_file",
        "dataset_parquet",
        "models_dir",
        "outputs_dir",
        "runs_dir",
        "figures_dir",
        "metrics_dir",
        "report_dir",
    )
    for key in relative_keys:
        if key in resolved and resolved[key]:
            p = Path(resolved[key])
            if not p.is_absolute():
                resolved[key] = str((_REPO_ROOT / p).resolve())
    cfg = dict(cfg)
    cfg["paths"] = resolved
    cfg["_repo_root"] = str(_REPO_ROOT)
    return cfg


def env_or_config(cfg: dict[str, Any], section: str, key: str, env_var: str | None = None) -> str | None:
    if env_var and os.environ.get(env_var):
        return os.environ[env_var]
    return cfg.get(section, {}).get(key)