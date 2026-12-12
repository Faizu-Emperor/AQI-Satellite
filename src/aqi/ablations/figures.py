"""Ablation bar chart."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def save_ablation_bar_chart(df: pd.DataFrame, out_path: Path) -> Path:
    summary = (
        df.groupby("ablation_id", as_index=False)
        .agg(
            test_rmse=("test_rmse", "mean"),
            test_rmse_std=("test_rmse", "std"),
        )
        .sort_values("ablation_id")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 4))
    x = range(len(summary))
    ax.bar(
        x,
        summary["test_rmse"],
        yerr=summary["test_rmse_std"].fillna(0),
        capsize=4,
        color="#1d3557",
    )
    ax.set_xticks(list(x))
    ax.set_xticklabels(summary["ablation_id"])
    ax.set_ylabel("Test RMSE (µg/m³)")
    ax.set_title("Ablation study (strict split; mean ± std over folds & seeds)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path