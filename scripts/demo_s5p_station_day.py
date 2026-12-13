#!/usr/bin/env python3
"""One station-day S5P extraction demo (no manifest writes)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from _common import load_config  # noqa: E402

from aqi.satellite.ee_init import init_earth_engine  # noqa: E402
from aqi.satellite.scalars import s5p_scalars  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "config.yaml")
    parser.add_argument("--station-id", type=int, required=True)
    parser.add_argument("--date", type=str, required=True, help="YYYY-MM-DD")
    parser.add_argument("--lat", type=float, required=True)
    parser.add_argument("--lon", type=float, required=True)
    args = parser.parse_args()

    import ee

    cfg = load_config(args.config)
    init_earth_engine(cfg)
    sat = cfg["satellite"]
    point = ee.Geometry.Point([args.lon, args.lat])
    out = s5p_scalars(sat, point, float(sat["buffer_km_s5p"]), args.date[:10], max_retries=3)

    print(f"station_id={args.station_id} date={args.date} buffer_km={sat['buffer_km_s5p']}")
    for k in ("s5p_no2", "s5p_co", "s5p_aer_ai", "s5p_valid_fraction"):
        print(f"  {k}: {out.get(k)}")
    if out.get("s5p_errors"):
        print(f"  s5p_errors: {out['s5p_errors']}")


if __name__ == "__main__":
    main()