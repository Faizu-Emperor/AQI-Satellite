#!/usr/bin/env python3
"""Stage 4: Merge labels, satellite, weather into dataset.parquet. See PLAN.md."""

from __future__ import annotations

import sys
from pathlib import Path

from _common import base_parser, load_cfg_from_args

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aqi.data.audit import write_data_audit  # noqa: E402
from aqi.data.build_dataset import build_dataset  # noqa: E402


def main() -> None:
    parser = base_parser(__doc__ or "")
    args = parser.parse_args()
    cfg = load_cfg_from_args(args)
    paths = cfg["paths"]

    result = build_dataset(cfg, smoke_test=args.smoke_test)
    frame = result.dataset

    parquet_path = Path(paths["dataset_parquet"])
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(parquet_path, index=False)

    audit_path = Path(paths["outputs_dir"]) / "data_audit.md"
    write_data_audit(result, frame, cfg, audit_path)

    print("Wrote:", parquet_path)
    print("Wrote:", audit_path)
    print("\n=== Stage 4 acceptance summary ===")
    print(f"Final rows: {len(frame)}")
    print(f"Columns: {len(frame.columns)} (includes patch_path + *_missing indicators)")
    print("Drop reasons:")
    for reason, count in sorted(result.drop_log.reasons.items(), key=lambda x: -x[1]):
        print(f"  {reason}: {count}")
    print(f"Stations in dataset: {frame['station_id'].nunique()}")


if __name__ == "__main__":
    main()