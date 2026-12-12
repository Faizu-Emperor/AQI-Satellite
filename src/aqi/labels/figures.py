"""Stage 1 QC figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def save_label_figures(labels: pd.DataFrame, figures_dir: Path) -> tuple[Path, Path]:
    figures_dir.mkdir(parents=True, exist_ok=True)

    frame = labels.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    coverage = (
        frame.groupby(frame["date"].dt.to_period("M"))["station_id"]
        .nunique()
        .sort_index()
    )

    fig, ax = plt.subplots(figsize=(10, 4))
    coverage.index = coverage.index.astype(str)
    coverage.plot(kind="bar", ax=ax, color="#336699")
    ax.set_title("Delhi-NCR OpenAQ stations with valid daily labels per month")
    ax.set_xlabel("Month")
    ax.set_ylabel("Station count")
    plt.xticks(rotation=45, ha="right")
    fig.tight_layout()
    coverage_path = figures_dir / "labels_date_coverage.png"
    fig.savefig(coverage_path, dpi=150)
    plt.close(fig)

    pm25 = frame["pm25"].dropna()
    fig, ax = plt.subplots(figsize=(8, 4))
    if len(pm25):
        ax.hist(pm25, bins=50, color="#CC5500", edgecolor="white")
    ax.set_title("PM2.5 daily label distribution (µg/m³)")
    ax.set_xlabel("PM2.5")
    ax.set_ylabel("Count")
    fig.tight_layout()
    hist_path = figures_dir / "labels_pm25_histogram.png"
    fig.savefig(hist_path, dpi=150)
    plt.close(fig)

    return coverage_path, hist_path