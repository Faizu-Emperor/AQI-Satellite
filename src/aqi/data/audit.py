"""Data audit report for Stage 4."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from aqi.data.build_dataset import BuildResult, DropLog


def _dataframe_to_markdown(frame: pd.DataFrame) -> str:
    headers = list(frame.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---:" if h.endswith("count") or "fraction" in h else "---" for h in headers) + " |",
    ]
    for row in frame.itertuples(index=False):
        cells = []
        for val in row:
            if isinstance(val, float):
                cells.append(f"{val:.4f}")
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def missingness_table(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows = []
    for col in columns:
        if col not in frame.columns:
            continue
        null_frac = float(frame[col].isna().mean())
        rows.append({"column": col, "null_fraction": null_frac, "null_count": int(frame[col].isna().sum())})
    return pd.DataFrame(rows).sort_values("null_fraction", ascending=False)


def write_data_audit(
    result: BuildResult,
    frame: pd.DataFrame,
    cfg: dict[str, Any],
    out_path: Path,
) -> None:
    per_station = frame.groupby("station_id").size().sort_values(ascending=False)
    numeric_cols = [
        c
        for c in frame.columns
        if c not in ("patch_path", "blh_source", "status", "error", "updated_at")
        and not c.endswith("_missing")
    ]
    miss = missingness_table(frame, numeric_cols)

    lines = [
        "# Data audit (Stage 4)",
        "",
        "## Row counts",
        f"- Labels (input): **{result.rows_labels}**",
        f"- After left join (labels + manifest + weather): **{result.rows_after_join}**",
        f"- Final dataset rows: **{len(frame)}**",
        f"- Total removed after join: **{result.rows_after_join - len(frame)}**",
        "",
        "## Rows dropped (by reason, applied in order)",
        "",
        "| Reason | Count |",
        "|---|---:|",
    ]
    for reason, count in sorted(result.drop_log.reasons.items(), key=lambda x: -x[1]):
        lines.append(f"| `{reason}` | {count} |")
    if not result.drop_log.reasons:
        lines.append("| (none) | 0 |")

    lines.extend(
        [
            "",
            "## Per-station row counts (final)",
            "",
            "```",
            per_station.head(20).to_string(),
            "```",
            "",
            "## Missingness (final dataset)",
            "",
            _dataframe_to_markdown(miss),
            "",
            "## Notes",
            f"- `min_valid_fraction` threshold from config: `{cfg['satellite'].get('min_valid_fraction')}`",
            "- Scalers are **not** fit in Stage 4; fit on train split only in later stages.",
            f"- Output parquet: `{cfg['paths']['dataset_parquet']}`",
        ]
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")