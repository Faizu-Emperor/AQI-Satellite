#!/usr/bin/env python3
"""
Repair missing Sentinel-5P fields in export_manifest.csv (Stage 2 follow-up).

Does not overwrite .npy patch files or non-S5P columns (except status/quality_flags/error).
"""

from __future__ import annotations

import sys
from pathlib import Path

from _common import base_parser, load_cfg_from_args

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aqi.satellite.ee_init import init_earth_engine  # noqa: E402
from aqi.satellite.manifest import load_manifest, save_manifest  # noqa: E402
from aqi.satellite.repair_s5p import load_stations, repair_s5p_manifest  # noqa: E402


def main() -> None:
    parser = base_parser(__doc__ or "")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Max manifest rows to repair (use 10 for a test batch)",
    )
    args = parser.parse_args()
    cfg = load_cfg_from_args(args)
    paths = cfg["paths"]
    drive_root = Path(paths["drive_root"])
    manifest_path = drive_root / Path(paths.get("export_manifest", "export_manifest.csv")).name
    repo_manifest = Path(paths["features_dir"]) / "export_manifest.csv"

    init_earth_engine(cfg)
    manifest = load_manifest(manifest_path if manifest_path.is_file() else repo_manifest)
    stations = load_stations(cfg)

    updated, stats = repair_s5p_manifest(
        cfg,
        manifest,
        stations,
        limit=args.limit,
        resume=args.resume,
    )

    save_manifest(updated, manifest_path)
    save_manifest(updated, repo_manifest)

    print("\n=== S5P repair summary ===")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    print(f"Manifest: {manifest_path}")
    print(f"Repo copy: {repo_manifest}")


if __name__ == "__main__":
    main()