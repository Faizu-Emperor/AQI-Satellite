#!/usr/bin/env python3
"""Stage 6: Tabular baselines. See PLAN.md."""

from __future__ import annotations

import sys
from pathlib import Path

from _common import base_parser, load_cfg_from_args

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aqi.train.baselines import run_baselines  # noqa: E402


def main() -> None:
    parser = base_parser(__doc__ or "")
    args = parser.parse_args()
    cfg = load_cfg_from_args(args)
    paths = cfg["paths"]
    metrics_dir = Path(paths["metrics_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    out_path = metrics_dir / "baselines.csv"

    result = run_baselines(cfg, smoke_test=args.smoke_test)
    result.rows.to_csv(out_path, index=False)

    print("Wrote:", out_path)
    print("\n=== Stage 6 acceptance summary ===")
    print(f"Metric rows: {len(result.rows)}")
    print(result.rows.groupby(["protocol", "model"])[["rmse", "r2", "category_accuracy"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()