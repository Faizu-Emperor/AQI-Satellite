"""Write configs/best.yaml from Optuna results."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


def _study_summary(study: Any, prefix: str) -> dict[str, Any]:
    return {
        f"{prefix}_best_value": study.best_value,
        f"{prefix}_best_params": study.best_params,
        f"{prefix}_n_trials": len(study.trials),
    }


def write_best_yaml(
    cfg: dict[str, Any],
    *,
    xgb_study: Any | None,
    lgb_study: Any | None,
    fusion_study: Any | None,
    out_path: Path,
) -> None:
    best = deepcopy(cfg)
    best.setdefault("tuning", {})
    best["tuning"]["source"] = "optuna_stage_10"

    if xgb_study:
        best["tuning"]["xgboost"] = {"best_rmse_cv": xgb_study.best_value, "params": xgb_study.best_params}
        best.setdefault("xgboost", {})
        best["xgboost"].update(xgb_study.best_params)

    if lgb_study:
        best["tuning"]["lightgbm"] = {"best_rmse_cv": lgb_study.best_value, "params": lgb_study.best_params}
        best.setdefault("lightgbm", {})
        best["lightgbm"].update(lgb_study.best_params)

    if fusion_study:
        fp = fusion_study.best_params
        best["tuning"]["fusion"] = {"best_rmse_val": fusion_study.best_value, "params": fp}
        best.setdefault("training", {})
        best["training"]["image_backbone"] = fp.get("image_backbone", best["training"].get("image_backbone"))
        best["training"]["learning_rate_heads"] = fp.get("learning_rate_heads", best["training"].get("learning_rate_heads"))
        best["training"]["learning_rate_backbone"] = fp.get(
            "learning_rate_backbone", best["training"].get("learning_rate_backbone")
        )
        best["training"]["weight_decay"] = fp.get("weight_decay", best["training"].get("weight_decay"))
        best["training"]["dropout"] = fp.get("dropout", best["training"].get("dropout"))
        best["training"]["huber_delta"] = fp.get("huber_delta", best["training"].get("huber_delta"))
        if "patch_size_px" in fp:
            best.setdefault("satellite", {})
            best["satellite"]["patch_size_px"] = fp["patch_size_px"]
        best.setdefault("fusion", {})
        best["fusion"]["image_embed_dim"] = fp.get("image_embed_dim", best["fusion"].get("image_embed_dim"))
        best["fusion"]["tabular_embed_dim"] = fp.get("tabular_embed_dim", best["fusion"].get("tabular_embed_dim"))
        best["fusion"]["fusion_hidden"] = fp.get("fusion_hidden", best["fusion"].get("fusion_hidden"))
        best.setdefault("optuna", {})
        best["optuna"]["fusion_augment_strength"] = fp.get("augment_strength")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(best, f, sort_keys=False, default_flow_style=False)