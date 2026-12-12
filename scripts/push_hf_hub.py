#!/usr/bin/env python3
"""Upload exported models/ artifacts to the Hugging Face Hub."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from _common import load_config  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "config.yaml")
    parser.add_argument("--repo-id", required=True, help="Hugging Face repo id, e.g. username/aqi-delhi-fusion")
    parser.add_argument("--private", action="store_true")
    parser.add_argument(
        "--patterns",
        nargs="*",
        default=["fusion_final.pt", "fusion_final.onnx", "xgb_final.json", "lgb_final.txt", "scaler.pkl", "metadata.json"],
        help="Files under models/ to upload",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    models_dir = Path(cfg["paths"]["models_dir"])

    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(args.repo_id, exist_ok=True, private=args.private)

    uploaded: list[str] = []
    for name in args.patterns:
        path = models_dir / name
        if not path.is_file():
            print("Skip (missing):", path)
            continue
        api.upload_file(
            path_or_fileobj=str(path),
            path_in_repo=f"models/{name}",
            repo_id=args.repo_id,
            repo_type="model",
        )
        uploaded.append(name)

    if not uploaded:
        raise SystemExit("No files uploaded. Run scripts/13_export_model.py first.")

    print("Uploaded to", args.repo_id, ":", ", ".join(uploaded))


if __name__ == "__main__":
    main()