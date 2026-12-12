#!/usr/bin/env python3
"""Stage 7: Image-only CNN training. See PLAN.md."""

from __future__ import annotations

import sys
from pathlib import Path

from _common import base_parser, load_cfg_from_args

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aqi.train.image_only import run_image_only_training  # noqa: E402
from aqi.train.run_logger import make_run_id  # noqa: E402


def main() -> None:
    parser = base_parser(__doc__ or "")
    parser.add_argument(
        "--fold",
        type=int,
        action="append",
        dest="folds",
        help="Strict fold id(s) to train (default: all 0-4, or fold 0 for smoke)",
    )
    args = parser.parse_args()
    cfg = load_cfg_from_args(args)

    if args.smoke_test:
        folds = args.folds or cfg.get("image_only", {}).get("smoke_folds", [0])
        run_id = make_run_id("image_only_smoke")
    else:
        folds = args.folds or cfg.get("image_only", {}).get("strict_folds", [0, 1, 2, 3, 4])
        run_id = make_run_id("image_only")

    results = run_image_only_training(
        cfg,
        folds=folds,
        smoke_test=args.smoke_test,
        resume=args.resume,
        run_id=run_id,
    )

    run_dir = Path(cfg["paths"]["runs_dir"]) / run_id
    print("Run directory:", run_dir)
    print("\n=== Stage 7 acceptance summary ===")
    for row in results:
        test = row["test"]
        print(
            f"fold {row['fold']} ({row['backbone']}): "
            f"test_rmse={test['rmse']:.3f} test_r2={test['r2']:.3f} "
            f"cat_acc={test['category_accuracy']:.3f} epochs={row['epochs_ran']}"
        )
    print("Training curves:", run_dir / "training_curves.png")


if __name__ == "__main__":
    main()