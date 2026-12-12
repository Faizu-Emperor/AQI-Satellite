#!/usr/bin/env python3
"""Stage 3: Weather and calendar features. See PLAN.md."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from _common import base_parser, load_cfg_from_args

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aqi.satellite.ee_init import init_earth_engine  # noqa: E402
from aqi.weather.fetch_runner import load_station_day_jobs, nan_rates, run_weather_fetch  # noqa: E402
from aqi.weather.figures import save_weather_distribution_plots  # noqa: E402

WEATHER_NUMERIC = [
    "t2m",
    "dewpoint",
    "rh",
    "wind_speed",
    "wind_dir_sin",
    "wind_dir_cos",
    "surface_pressure",
    "precipitation",
    "blh",
]


def main() -> None:
    parser = base_parser(__doc__ or "")
    args = parser.parse_args()
    cfg = load_cfg_from_args(args)
    paths = cfg["paths"]
    weather_cfg = cfg["weather"]

    init_earth_engine(cfg)
    weather = run_weather_fetch(cfg, resume=args.resume, smoke_test=args.smoke_test)

    out_path = Path(paths["weather_file"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    weather.to_csv(out_path, index=False)

    fig_path = save_weather_distribution_plots(weather, Path(paths["figures_dir"]))

    rates = nan_rates(weather, WEATHER_NUMERIC)
    warn_thr = float(weather_cfg.get("nan_warn_threshold", 0.5))
    summary = {
        "rows": len(weather),
        "nan_fraction": rates.to_dict(),
        "output": str(out_path),
        "figure": str(fig_path),
    }
    summary_path = Path(paths["figures_dir"]) / "stage3_weather_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    jobs, _ = load_station_day_jobs(cfg)
    if args.smoke_test:
        jobs = jobs.head(3)

    print("Wrote:", out_path)
    print("Wrote:", fig_path)
    print("\n=== Stage 3 acceptance summary ===")
    print(f"Station-days: {len(weather)} (requested {len(jobs)})")
    print("NaN fraction per feature:")
    for col, frac in rates.items():
        flag = " !! HIGH" if frac > warn_thr else ""
        print(f"  {col}: {frac:.1%}{flag}")
    high = rates[rates > warn_thr]
    if len(high):
        print("Review gaps above before merge (Stage 4). CDS BLH may require cdsapi+xarray; Open-Meteo is used as fallback.")
    else:
        print("No feature exceeds NaN warning threshold.")


if __name__ == "__main__":
    main()