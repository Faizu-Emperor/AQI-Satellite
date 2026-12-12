"""Weather feature distribution plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PLOT_COLUMNS = [
    "t2m",
    "dewpoint",
    "rh",
    "wind_speed",
    "surface_pressure",
    "precipitation",
    "blh",
    "doy_sin",
    "doy_cos",
]


def save_weather_distribution_plots(frame: pd.DataFrame, figures_dir: Path) -> Path:
    figures_dir.mkdir(parents=True, exist_ok=True)
    cols = [c for c in PLOT_COLUMNS if c in frame.columns and frame[c].notna().any()]
    n = len(cols)
    cols_per_row = 3
    rows = (n + cols_per_row - 1) // cols_per_row
    fig, axes = plt.subplots(rows, cols_per_row, figsize=(cols_per_row * 4, rows * 3))
    axes_flat = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for ax, col in zip(axes_flat, cols):
        series = frame[col].dropna()
        ax.hist(series, bins=40, color="#2a6f97", edgecolor="white")
        ax.set_title(col)
        ax.set_ylabel("count")

    for ax in axes_flat[len(cols) :]:
        ax.axis("off")

    fig.suptitle("Weather + calendar feature distributions (station-days)")
    fig.tight_layout()
    out = figures_dir / "weather_feature_distributions.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out