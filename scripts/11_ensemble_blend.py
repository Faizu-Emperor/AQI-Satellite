#!/usr/bin/env python3
"""Stage 11: Seed ensemble and blending. See PLAN.md."""

from __future__ import annotations

import sys
from pathlib import Path

from _common import base_parser, load_cfg_from_args

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aqi.ensemble.pipeline import run_ensemble, save_ensemble_outputs  # noqa: E402


def resolve_config_path(cli_path: Path) -> Path:
    if cli_path.is_file():
        return cli_path
    best = ROOT / "configs" / "best.yaml"
    if best.is_file():
        return best
    return ROOT / "configs" / "config.yaml"


def main() -> None:
    parser = base_parser(__doc__ or "")
    parser.add_argument(
        "--train-missing-fusion",
        action="store_true",
        help="Train fusion checkpoints on Drive if missing (uses best training config)",
    )
    args = parser.parse_args()
    config_path = resolve_config_path(args.config)
    if config_path != args.config:
        print("Using config:", config_path)
    args.config = config_path
    cfg = load_cfg_from_args(args)

    result = run_ensemble(
        cfg,
        smoke_test=args.smoke_test,
        train_missing_fusion=args.train_missing_fusion,
    )
    csv_path, weights_path = save_ensemble_outputs(cfg, result)

    print("Wrote:", csv_path)
    print("Wrote:", weights_path)
    print("\n=== Blend weights (fit on strict OOF validation only) ===")
    for name, w in result.weights.items():
        print(f"  {name}: {w:.4f}")
    print("\nOOF validation RMSE:")
    for name, rmse in result.oof_metrics.items():
        print(f"  {name}: {rmse:.4f}")

    print("\n=== Stage 11 acceptance summary (strict split, pooled test) ===")
    print(f"Best single model: {result.best_single_model} (RMSE={result.best_single_rmse:.4f})")
    print(f"Blended RMSE: {result.blend_rmse:.4f}")
    if result.blend_beats_best_single:
        print("Blend beats best single model on strict test: YES")
    else:
        print("Blend beats best single model on strict test: NO (document honestly in report)")


if __name__ == "__main__":
    main()