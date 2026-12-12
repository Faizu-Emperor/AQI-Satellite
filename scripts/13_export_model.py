#!/usr/bin/env python3
"""Stage 13: Export final model and metadata. See PLAN.md."""

from __future__ import annotations

import sys
from pathlib import Path

from _common import base_parser, load_cfg_from_args

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aqi.export.bundle import export_models  # noqa: E402


def resolve_config_path(cli_path: Path) -> Path:
    if cli_path.is_file():
        return cli_path
    best = ROOT / "configs" / "best.yaml"
    if best.is_file():
        return best
    return ROOT / "configs" / "config.yaml"


def main() -> None:
    parser = base_parser(__doc__ or "")
    parser.add_argument("--export-onnx", action="store_true", help="Also write models/fusion_final.onnx")
    args = parser.parse_args()
    config_path = resolve_config_path(args.config)
    if config_path != args.config:
        print("Using config:", config_path)
    args.config = config_path
    cfg = load_cfg_from_args(args)

    export_onnx = args.export_onnx or bool(cfg.get("export", {}).get("export_onnx", False))
    paths = export_models(cfg, smoke_test=args.smoke_test, export_onnx=export_onnx)

    print("Wrote:", paths.fusion_pt)
    print("Wrote:", paths.xgb_json)
    print("Wrote:", paths.lgb_txt)
    print("Wrote:", paths.scaler_pkl)
    print("Wrote:", paths.metadata_json)
    print("Wrote:", paths.regression_check_json)
    if export_onnx and paths.fusion_onnx.is_file():
        print("Wrote:", paths.fusion_onnx)

    print("\n=== Stage 13 acceptance summary ===")
    meta = paths.metadata_json.read_text(encoding="utf-8")
    print(f"Metadata bytes: {len(meta)}")
    print("Regression vectors:", paths.regression_check_json)


if __name__ == "__main__":
    main()