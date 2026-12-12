"""Shared CLI helpers for pipeline scripts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aqi.config import load_config  # noqa: E402


def base_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "config.yaml",
        help="Path to config.yaml",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from checkpoints / skip completed work",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Quick sanity run (training scripts only)",
    )
    return parser


def load_cfg_from_args(args: argparse.Namespace):
    return load_config(args.config)