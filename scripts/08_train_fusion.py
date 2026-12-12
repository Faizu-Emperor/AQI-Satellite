#!/usr/bin/env python3
"""Stage 8: Multimodal fusion training. See PLAN.md."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from _common import base_parser, load_cfg_from_args

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aqi.train.fusion import run_fusion_training  # noqa: E402
from aqi.train.run_logger import make_run_id  # noqa: E402


def build_jobs(cfg: dict[str, Any], smoke_test: bool) -> list[tuple[str, int | None, int]]:
    fusion_cfg = cfg.get("fusion", {})
    seeds = list(fusion_cfg.get("seeds", cfg.get("project", {}).get("ensemble_seeds", [42, 7, 123])))
    if smoke_test:
        protocol = fusion_cfg.get("smoke_protocol", "temporal_holdout")
        return [(protocol, None, seeds[0])]

    jobs: list[tuple[str, int | None, int]] = []
    for fold in fusion_cfg.get("strict_folds", [0, 1, 2, 3, 4]):
        for seed in seeds:
            jobs.append(("leave_station_out", int(fold), int(seed)))
    if bool(fusion_cfg.get("include_temporal_holdout", True)):
        for seed in seeds:
            jobs.append(("temporal_holdout", None, int(seed)))
    return jobs


def filter_jobs(
    jobs: list[tuple[str, int | None, int]],
    *,
    protocol: str | None,
    fold: int | None,
    seed: int | None,
) -> list[tuple[str, int | None, int]]:
    out = jobs
    if protocol:
        out = [j for j in out if j[0] == protocol]
    if fold is not None:
        out = [j for j in out if j[1] == fold]
    if seed is not None:
        out = [j for j in out if j[2] == seed]
    return out


def main() -> None:
    parser = base_parser(__doc__ or "")
    parser.add_argument("--protocol", type=str, default=None, help="Run only this split protocol")
    parser.add_argument("--fold", type=int, default=None, help="Strict fold index (leave_station_out only)")
    parser.add_argument("--seed", type=int, default=None, help="Run only this random seed")
    args = parser.parse_args()
    cfg = load_cfg_from_args(args)

    smoke = args.smoke_test
    run_id = make_run_id("fusion_smoke" if smoke else "fusion")
    jobs = filter_jobs(
        build_jobs(cfg, smoke),
        protocol=args.protocol,
        fold=args.fold,
        seed=args.seed,
    )
    if not jobs:
        raise SystemExit("No fusion jobs match the requested filters.")

    df = run_fusion_training(cfg, jobs=jobs, smoke_test=smoke, resume=args.resume, run_id=run_id)
    metrics_path = Path(cfg["paths"]["metrics_dir"]) / "fusion.csv"

    print("Run directory:", Path(cfg["paths"]["runs_dir"]) / run_id)
    print("Wrote:", metrics_path)
    print("\n=== Stage 8 acceptance summary ===")
    print(f"Jobs scheduled: {len(jobs)}")
    print(df[["protocol", "fold", "seed", "test_rmse", "test_r2", "test_category_accuracy", "train_seconds"]].to_string(index=False))


if __name__ == "__main__":
    main()