"""Evaluation plots for Stage 12."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aqi.eval.metrics import category_confusion_df


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_pred_vs_actual(frame: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    x = frame["pm25_true"].to_numpy(dtype=float)
    y = frame["pred_blend"].to_numpy(dtype=float)
    ax.scatter(x, y, alpha=0.25, s=12, edgecolors="none")
    lim = max(float(np.nanpercentile(np.r_[x, y], 99)), 1.0)
    ax.plot([0, lim], [0, lim], "k--", linewidth=1)
    ax.set_xlabel("Observed PM2.5 (µg/m³)")
    ax.set_ylabel("Predicted PM2.5 (µg/m³)")
    ax.set_title("Strict test: predicted vs actual (blend)")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    _save(fig, path)


def plot_residuals_by_month(frame: pd.DataFrame, path: Path) -> None:
    tmp = frame.copy()
    tmp["month"] = pd.to_datetime(tmp["date"]).dt.month
    tmp["residual"] = tmp["pred_blend"] - tmp["pm25_true"]
    by_m = tmp.groupby("month")["residual"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(by_m["month"], by_m["residual"], color="steelblue")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Month")
    ax.set_ylabel("Mean residual (pred − true)")
    ax.set_title("Residual bias by month (strict test)")
    _save(fig, path)


def plot_timeseries_stations(frame: pd.DataFrame, station_ids: list[str], path: Path) -> None:
    fig, axes = plt.subplots(len(station_ids), 1, figsize=(10, 3 * len(station_ids)), sharex=True)
    if len(station_ids) == 1:
        axes = [axes]
    for ax, sid in zip(axes, station_ids):
        sub = frame[frame["station_id"].astype(str) == str(sid)].sort_values("date")
        if sub.empty:
            continue
        dates = pd.to_datetime(sub["date"])
        ax.plot(dates, sub["pm25_true"], label="observed", linewidth=1.2)
        ax.plot(dates, sub["pred_blend"], label="blend", linewidth=1.0, alpha=0.9)
        if "uncertainty_pm25" in sub.columns and sub["uncertainty_pm25"].notna().any():
            std = sub["uncertainty_pm25"].to_numpy(dtype=float)
            ax.fill_between(
                dates,
                sub["pred_blend"] - std,
                sub["pred_blend"] + std,
                alpha=0.2,
                label="± seed std",
            )
        ax.set_ylabel("PM2.5")
        ax.set_title(f"Station {sid}")
        ax.legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("Date")
    fig.suptitle("Time series on strict test holds")
    fig.tight_layout()
    _save(fig, path)


def plot_confusion_matrix(frame: pd.DataFrame, path: Path) -> None:
    cm = category_confusion_df(frame["pm25_true"].to_numpy(), frame["pred_blend"].to_numpy())
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm.values, cmap="Blues")
    ax.set_xticks(range(len(cm.columns)), cm.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(cm.index)), cm.index)
    ax.set_xlabel("Predicted category")
    ax.set_ylabel("True category")
    ax.set_title("CPCB category confusion matrix (strict test)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    _save(fig, path)


def plot_xgb_importance(importances: pd.Series, path: Path, *, top_n: int = 20) -> None:
    top = importances.sort_values(ascending=False).head(top_n)[::-1]
    fig, ax = plt.subplots(figsize=(7, max(4, 0.25 * len(top))))
    ax.barh(top.index, top.values, color="forestgreen")
    ax.set_xlabel("Gain importance")
    ax.set_title("XGBoost feature importance (strict train fit)")
    _save(fig, path)