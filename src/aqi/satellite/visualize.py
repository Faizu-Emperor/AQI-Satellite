"""Render sample patch grids for Stage 2 QC."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def render_sample_patch_grid(
    manifest: pd.DataFrame,
    *,
    figures_dir: Path,
    n_samples: int = 12,
    seed: int = 42,
) -> Path:
    ok = manifest[manifest["status"] == "ok"].copy()
    ok = ok[ok["patch_path"].notna()]
    if ok.empty:
        raise RuntimeError("No completed patches in manifest to render.")

    sample = ok.sample(n=min(n_samples, len(ok)), random_state=seed)
    cols = 4
    rows = int(np.ceil(len(sample) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
    axes_flat = np.atleast_1d(axes).flatten()

    for ax, (_, row) in zip(axes_flat, sample.iterrows()):
        patch = np.load(row["patch_path"])
        if patch.ndim == 3 and patch.shape[0] >= 3:
            rgb = patch[:3]
            rgb = np.moveaxis(rgb, 0, -1)
            lo, hi = np.percentile(rgb[rgb > 0], [2, 98]) if np.any(rgb > 0) else (0, 1)
            rgb = np.clip((rgb - lo) / (hi - lo + 1e-6), 0, 1)
            ax.imshow(rgb)
        else:
            ax.imshow(patch[0] if patch.ndim == 3 else patch, cmap="gray")
        ax.set_title(f"{row['station_id']} {row['date']}", fontsize=8)
        ax.axis("off")

    for ax in axes_flat[len(sample) :]:
        ax.axis("off")

    fig.suptitle("Sample Sentinel-2 patches (cloud-masked median composite)")
    fig.tight_layout()
    out = figures_dir / "sample_patches_grid.png"
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out