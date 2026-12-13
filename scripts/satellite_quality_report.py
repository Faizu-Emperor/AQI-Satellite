#!/usr/bin/env python3
"""Satellite export manifest quality report (CSV + console summary)."""

from __future__ import annotations

import sys
from pathlib import Path

from _common import base_parser, load_cfg_from_args

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aqi.satellite.manifest import load_manifest  # noqa: E402
from aqi.satellite.quality_report import build_quality_report  # noqa: E402


def main() -> None:
    args = base_parser(__doc__ or "").parse_args()
    cfg = load_cfg_from_args(args)
    paths = cfg["paths"]
    drive_root = Path(paths["drive_root"])
    manifest_path = drive_root / Path(paths.get("export_manifest", "export_manifest.csv")).name
    repo_manifest = Path(paths["features_dir"]) / "export_manifest.csv"
    report_dir = Path(paths.get("metrics_dir", paths["outputs_dir"] + "/metrics"))
    report_dir.mkdir(parents=True, exist_ok=True)

    path = manifest_path if manifest_path.is_file() else repo_manifest
    manifest = load_manifest(path)
    summary_df, meta = build_quality_report(manifest)

    out_csv = report_dir / "satellite_quality_summary.csv"
    summary_df.to_csv(out_csv, index=False)
    meta["by_station"].to_csv(report_dir / "satellite_quality_by_station.csv", index=False)
    meta["by_date"].to_csv(report_dir / "satellite_quality_by_date.csv", index=False)

    print("\n=== Satellite quality report ===")
    print(f"Manifest: {path}")
    print(f"Total records: {meta['total']}")
    print(f"  ok: {meta['ok']}  partial: {meta['partial']}  failed: {meta['failed']}")
    print("\nFeature availability:")
    for _, r in summary_df.iterrows():
        if str(r["metric"]).endswith("_present_pct"):
            print(f"  {r['metric']}: {r['value']}%")
    print(f"\nWrote {out_csv}")


if __name__ == "__main__":
    main()