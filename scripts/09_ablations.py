#!/usr/bin/env python3
"""Stage 9: Input ablations A0–A6. See PLAN.md."""

from __future__ import annotations

import sys
from pathlib import Path

from _common import base_parser, load_cfg_from_args

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aqi.ablations.definitions import ablation_jobs  # noqa: E402
from aqi.train.ablations import manifest_path, run_ablations  # noqa: E402


def main() -> None:
    parser = base_parser(__doc__ or "")
    args = parser.parse_args()
    cfg = load_cfg_from_args(args)

    jobs = ablation_jobs(cfg, smoke_test=args.smoke_test)
    df = run_ablations(cfg, smoke_test=args.smoke_test, resume=args.resume)

    metrics_csv = Path(cfg["paths"]["metrics_dir"]) / "ablations.csv"
    fig = Path(cfg["paths"]["figures_dir"]) / "ablations_rmse_bar.png"

    print("Wrote:", metrics_csv)
    print("Manifest:", manifest_path(cfg))
    if fig.is_file():
        print("Wrote:", fig)
    print("\n=== Stage 9 acceptance summary ===")
    print(f"Jobs scheduled this run: {len(jobs)}")
    if not df.empty:
        summary = (
            df[df["status"] == "ok"]
            .groupby("ablation_id")["test_rmse"]
            .agg(["mean", "std", "count"])
            .round(3)
        )
        print(summary.to_string())
    else:
        print("No results yet.")


if __name__ == "__main__":
    main()