#!/usr/bin/env python3
"""Stage 5: Train/val/test splits (strict, temporal, reference). See PLAN.md."""

from __future__ import annotations

import sys
from pathlib import Path

from _common import base_parser, load_cfg_from_args

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aqi.data.splits import build_all_splits, date_overlap, save_splits, station_overlap  # noqa: E402


def main() -> None:
    parser = base_parser(__doc__ or "")
    args = parser.parse_args()
    cfg = load_cfg_from_args(args)
    splits_dir = Path(cfg["paths"]["splits_dir"])

    frame, strict_folds, temporal, random_ref = build_all_splits(cfg)
    save_splits(splits_dir, strict_folds, temporal, random_ref)

    print("Wrote splits to:", splits_dir)
    print("\n=== Stage 5 acceptance summary ===")
    print(f"Dataset rows: {len(frame)}")
    print(f"Strict folds: {len(strict_folds)}")
    for fold in strict_folds:
        overlap = station_overlap(fold["train_idx"], fold["val_idx"], fold["test_idx"], frame)
        print(
            f"  fold {fold['fold']}: train={len(fold['train_idx'])} val={len(fold['val_idx'])} "
            f"test={len(fold['test_idx'])} test_stations={len(fold['test_station_ids'])} "
            f"station_overlap={len(overlap)}"
        )
    temporal_dates = date_overlap(
        temporal["train_idx"], temporal["val_idx"], temporal["test_idx"], frame
    )
    print(
        f"Temporal: train={len(temporal['train_idx'])} val={len(temporal['val_idx'])} "
        f"test={len(temporal['test_idx'])} date_overlap={len(temporal_dates)}"
    )
    print(
        f"Random (reference_only={random_ref['reference_only']}): "
        f"train={len(random_ref['train_idx'])} val={len(random_ref['val_idx'])} "
        f"test={len(random_ref['test_idx'])}"
    )


if __name__ == "__main__":
    main()