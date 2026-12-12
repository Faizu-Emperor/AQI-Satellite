#!/usr/bin/env python3
"""Stage 10: Optuna hyperparameter search. See PLAN.md."""

from __future__ import annotations

import sys
from pathlib import Path

from _common import base_parser, load_cfg_from_args

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aqi.tune.best_config import write_best_yaml  # noqa: E402
from aqi.tune.fusion_study import run_fusion_study  # noqa: E402
from aqi.tune.storage import sqlite_url  # noqa: E402
from aqi.tune.tabular_study import run_tabular_study  # noqa: E402


def main() -> None:
    parser = base_parser(__doc__ or "")
    parser.add_argument("--tabular-only", action="store_true", help="Tune XGBoost/LightGBM only")
    parser.add_argument("--fusion-only", action="store_true", help="Tune fusion model only")
    args = parser.parse_args()
    cfg = load_cfg_from_args(args)
    resume = args.resume

    run_tabular = not args.fusion_only
    run_fusion = not args.tabular_only

    xgb_study = lgb_study = fusion_study = None

    if run_tabular:
        print("=== Optuna: XGBoost (GroupKFold CV) ===")
        print("Storage:", sqlite_url(cfg, "tabular_xgboost.db"))
        xgb_study = run_tabular_study(cfg, model_type="xgboost", smoke_test=args.smoke_test, resume=resume)
        print(f"Best XGBoost CV RMSE: {xgb_study.best_value:.4f}")
        print("Best params:", xgb_study.best_params)

        print("\n=== Optuna: LightGBM (GroupKFold CV) ===")
        print("Storage:", sqlite_url(cfg, "tabular_lightgbm.db"))
        lgb_study = run_tabular_study(cfg, model_type="lightgbm", smoke_test=args.smoke_test, resume=resume)
        print(f"Best LightGBM CV RMSE: {lgb_study.best_value:.4f}")
        print("Best params:", lgb_study.best_params)

    if run_fusion:
        print("\n=== Optuna: Fusion (short epochs, MedianPruner) ===")
        print("Storage:", sqlite_url(cfg, "fusion.db"))
        fusion_study = run_fusion_study(cfg, smoke_test=args.smoke_test, resume=resume)
        print(f"Best fusion val RMSE: {fusion_study.best_value:.4f}")
        print("Best params:", fusion_study.best_params)

    best_path = ROOT / "configs" / "best.yaml"
    write_best_yaml(cfg, xgb_study=xgb_study, lgb_study=lgb_study, fusion_study=fusion_study, out_path=best_path)

    print("\n=== Stage 10 acceptance summary ===")
    print("Wrote:", best_path)
    if xgb_study:
        print(f"XGBoost trials: {len(xgb_study.trials)} best={xgb_study.best_value:.4f}")
    if lgb_study:
        print(f"LightGBM trials: {len(lgb_study.trials)} best={lgb_study.best_value:.4f}")
    if fusion_study:
        print(f"Fusion trials: {len(fusion_study.trials)} best={fusion_study.best_value:.4f}")


if __name__ == "__main__":
    main()