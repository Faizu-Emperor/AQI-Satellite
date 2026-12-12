"""Optuna SQLite storage on Google Drive."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def sqlite_url(cfg: dict[str, Any], db_name: str) -> str:
    optuna_cfg = cfg.get("optuna", {})
    subdir = optuna_cfg.get("storage_subdir", "optuna")
    drive = Path(cfg["paths"]["drive_root"])
    db_dir = drive / subdir
    db_dir.mkdir(parents=True, exist_ok=True)
    db_path = (db_dir / db_name).resolve()
    return f"sqlite:///{db_path}"