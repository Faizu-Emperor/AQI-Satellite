#!/usr/bin/env python3
"""Stage 2: Satellite export via Earth Engine. See PLAN.md."""

from __future__ import annotations

import sys
from pathlib import Path

from _common import base_parser, load_cfg_from_args

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aqi.satellite.ee_init import init_earth_engine  # noqa: E402
from aqi.satellite.export_runner import load_export_jobs, run_exports  # noqa: E402
from aqi.satellite.manifest import acceptance_summary, load_manifest  # noqa: E402
from aqi.satellite.visualize import render_sample_patch_grid  # noqa: E402


def main() -> None:
    parser = base_parser(__doc__ or "")
    parser.add_argument(
        "--render-sample-grid",
        action="store_true",
        help="Render 12 random exported patches to outputs/figures/sample_patches_grid.png",
    )
    parser.add_argument(
        "--submit-geotiff-tasks",
        action="store_true",
        help="Additionally queue batched Export.image.toDrive GeoTIFF tasks (RGB) per patch",
    )
    args = parser.parse_args()
    cfg = load_cfg_from_args(args)
    paths = cfg["paths"]
    drive_root = Path(paths["drive_root"])
    manifest_path = drive_root / Path(paths.get("export_manifest", "export_manifest.csv")).name
    figures_dir = Path(paths["figures_dir"])

    if args.render_sample_grid:
        manifest = load_manifest(manifest_path)
        if manifest.empty:
            manifest = load_manifest(Path(paths["features_dir"]) / "export_manifest.csv")
        out = render_sample_patch_grid(manifest, figures_dir=figures_dir)
        print("Wrote sample grid:", out)
        return

    init_earth_engine(cfg)

    manifest = run_exports(
        cfg,
        resume=args.resume,
        smoke_test=args.smoke_test,
        submit_geotiff_tasks=args.submit_geotiff_tasks,
    )

    jobs = load_export_jobs(cfg)
    if args.smoke_test:
        jobs = jobs.head(3)
    summary = acceptance_summary(manifest, jobs)
    print("\n=== Stage 2 acceptance summary ===")
    print(f"Requested station-days: {summary['requested']}")
    print(f"Exported ok: {summary['ok']}  failed: {summary['failed']}")
    print(f"Success rate: {summary['success_rate']:.1%} (target ≥95% on full run)")
    print(f"Manifest: {manifest_path}")
    print(f"Repo copy: {Path(paths['features_dir']) / 'export_manifest.csv'}")
    if summary["meets_95pct"]:
        print("✓ Meets 95% export target for this run set.")
    else:
        print("✗ Below 95% for this run set — re-run with --resume after fixing errors.")


if __name__ == "__main__":
    main()