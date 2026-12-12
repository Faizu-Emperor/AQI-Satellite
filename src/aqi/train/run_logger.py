"""Run directory logging under outputs/runs/."""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
def make_run_id(prefix: str) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}_{ts}"


def git_hash(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root, text=True)
        return out.strip()
    except Exception:
        return "unknown"


def init_run_dir(cfg: dict[str, Any], run_id: str) -> Path:
    run_dir = Path(cfg["paths"]["runs_dir"]) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    repo = Path(cfg["_repo_root"])
    config_src = repo / "configs" / "config.yaml"
    if config_src.is_file():
        shutil.copy(config_src, run_dir / "config.yaml")
    meta = {"run_id": run_id, "git_hash": git_hash(repo)}
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return run_dir


def append_epoch_log(run_dir: Path, row: dict[str, Any]) -> None:
    path = run_dir / "train_log.csv"
    df = pd.DataFrame([row])
    if path.is_file():
        df.to_csv(path, mode="a", header=False, index=False)
    else:
        df.to_csv(path, index=False)


def save_curves(run_dir: Path) -> None:
    path = run_dir / "train_log.csv"
    if not path.is_file():
        return
    log = pd.read_csv(path)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(log["epoch"], log["train_loss"], label="train_loss")
    if "val_rmse" in log.columns:
        ax.plot(log["epoch"], log["val_rmse"], label="val_rmse")
    ax.set_xlabel("epoch")
    ax.legend()
    fig.tight_layout()
    fig.savefig(run_dir / "training_curves.png", dpi=150)
    plt.close(fig)


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")