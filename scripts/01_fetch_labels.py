#!/usr/bin/env python3
"""Stage 1: Ground-truth labels from OpenAQ v3. See PLAN.md."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from _common import base_parser, load_cfg_from_args

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aqi.labels.fetch_openaq import fetch_labels_openaq  # noqa: E402
from aqi.labels.figures import save_label_figures  # noqa: E402


def _print_acceptance(stations: pd.DataFrame, labels: pd.DataFrame, figures_dir: Path) -> None:
    print("\n=== Stage 1 acceptance summary ===")
    print(f"Stations: {len(stations)}")
    if stations.empty:
        print("No stations exported.")
        return

    per_station = labels.groupby("station_id").size().sort_values(ascending=False)
    print("Valid station-days per station (top 10):")
    print(per_station.head(10).to_string())

    print(f"\nTotal valid station-days: {len(labels)}")
    print(f"Date range in labels: {labels['date'].min()} → {labels['date'].max()}")
    coverage_plot = figures_dir / "labels_date_coverage.png"
    hist_plot = figures_dir / "labels_pm25_histogram.png"
    print(f"Figures: {coverage_plot}, {hist_plot}")


def main() -> None:
    parser = base_parser(__doc__ or "")
    args = parser.parse_args()
    cfg = load_cfg_from_args(args)
    paths = cfg["paths"]

    stations_path = Path(paths["stations_file"])
    labels_path = Path(paths["labels_daily_file"])
    figures_dir = Path(paths["figures_dir"])
    stations_path.parent.mkdir(parents=True, exist_ok=True)
    labels_path.parent.mkdir(parents=True, exist_ok=True)

    stations, labels, stats = fetch_labels_openaq(cfg, resume=args.resume, smoke_test=args.smoke_test)

    stations.to_csv(stations_path, index=False)
    labels.to_csv(labels_path, index=False)

    if labels.empty:
        print("\nNo daily labels were produced (empty hourly/daily after filters or no archive/API data).")
        print("Wrote empty outputs with correct columns:", stations_path, labels_path)
        raise SystemExit(1)

    save_label_figures(labels, figures_dir)

    summary_path = figures_dir / "stage1_fetch_summary.json"
    per_station = labels.groupby("station_id").size().to_dict() if not labels.empty else {}
    summary_path.write_text(
        json.dumps(
            {
                **stats,
                "station_day_counts": {str(k): int(v) for k, v in per_station.items()},
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("Wrote:", stations_path)
    print("Wrote:", labels_path)
    _print_acceptance(stations, labels, figures_dir)


if __name__ == "__main__":
    main()