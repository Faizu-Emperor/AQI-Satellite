#!/usr/bin/env python3
"""Stage 12: Evaluation and explainability. See PLAN.md."""

from __future__ import annotations

import sys
from pathlib import Path

from _common import base_parser, load_cfg_from_args

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aqi.eval.report_pipeline import run_evaluation_report  # noqa: E402


def resolve_config_path(cli_path: Path) -> Path:
    if cli_path.is_file():
        return cli_path
    best = ROOT / "configs" / "best.yaml"
    if best.is_file():
        return best
    return ROOT / "configs" / "config.yaml"


def main() -> None:
    parser = base_parser(__doc__ or "")
    parser.add_argument("--skip-gradcam", action="store_true", help="Skip Grad-CAM (no grad-cam package / faster)")
    parser.add_argument("--skip-shap", action="store_true", help="Skip SHAP plots")
    args = parser.parse_args()
    config_path = resolve_config_path(args.config)
    if config_path != args.config:
        print("Using config:", config_path)
    args.config = config_path
    cfg = load_cfg_from_args(args)

    result = run_evaluation_report(
        cfg,
        smoke_test=args.smoke_test,
        skip_gradcam=args.skip_gradcam,
        skip_shap=args.skip_shap,
    )

    print("Report directory:", result.report_dir)
    print("Wrote:", result.results_md)
    print("\n=== Stage 12 acceptance summary ===")
    h = result.headline
    print(
        f"Strict pooled blend — RMSE={h['rmse']:.4f}, MAE={h['mae']:.4f}, R²={h['r2']:.4f}, "
        f"Pearson r={h['pearson_r']:.4f}, cat acc={h['category_accuracy']:.4f}"
    )


if __name__ == "__main__":
    main()