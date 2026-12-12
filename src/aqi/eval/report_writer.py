"""Generate outputs/report/results.md from evaluation artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


def write_results_md(
    path: Path,
    *,
    cfg: dict[str, Any],
    headline: dict[str, float],
    weights: dict[str, float],
    refs: dict[str, Any],
    pred_frame: pd.DataFrame,
    gradcam_paths: list[Path],
    shap_path: Path | None,
    smoke_test: bool,
) -> None:
    lines: list[str] = [
        "# Delhi-NCR PM2.5 from satellite + weather — results",
        "",
        "Primary evaluation: **leave-station-out strict split**, pooled test predictions.",
        "",
        "## Headline metrics (blend)",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
    ]
    for key in ("rmse", "mae", "r2", "pearson_r", "category_accuracy", "within_1_category_accuracy"):
        val = headline.get(key, float("nan"))
        lines.append(f"| {key} | {val:.4f} |")
    lines.append(f"| n_test | {len(pred_frame)} |")
    lines.append("")
    lines.append("## Ensemble blend weights (Stage 11)")
    lines.append("")
    for name, w in weights.items():
        lines.append(f"- **{name}**: {w:.4f}")
    verdict = refs.get("ensemble_verdict")
    if isinstance(verdict, dict):
        st = verdict.get("strict_test_pooled") or {}
        if st:
            lines.append("")
            lines.append(
                f"Blend beats best single on strict test: **{st.get('blend_beats_best_single')}** "
                f"(best single `{st.get('best_single_model')}` RMSE={st.get('best_single_rmse')}, "
                f"blend RMSE={st.get('blend_rmse')})."
            )
    lines.extend(
        [
            "",
            "## Uncertainty",
            "",
            "± band uses **standard deviation across fusion seeds** per row (`uncertainty_pm25`).",
            "",
            "## Artifacts",
            "",
            "- `strict_test_predictions.parquet` — row-level test predictions",
            "- `confusion_matrix.csv`, breakdown CSVs, `headline_metrics.csv`",
            "- Figures under `figures/` (scatter, residuals, confusion, time series, XGB importance)",
        ]
    )
    if gradcam_paths:
        lines.append(f"- Grad-CAM overlays: {len(gradcam_paths)} images in `figures/gradcam/`")
    if shap_path:
        lines.append(f"- SHAP summary: `{shap_path.relative_to(path.parent)}`")
    lines.append("")
    lines.append("## Reference tables (from earlier stages)")
    for name in ("baselines", "ablations", "ensemble"):
        df = refs.get(name)
        if isinstance(df, pd.DataFrame) and not df.empty:
            if name == "ensemble":
                sub = df[(df["fold"] == -1) & (df["model"].isin(["blend", "fusion_mean", "xgboost", "lightgbm"]))]
            elif name == "baselines":
                sub = df[df["protocol"] == "leave_station_out"].groupby("model").mean(numeric_only=True)
            else:
                sub = df.head(12)
            lines.append(f"### {name}")
            lines.append("")
            lines.append("```")
            lines.append(sub.round(4).to_string())
            lines.append("```")
            lines.append("")

    lines.append("## Limitations")
    lines.append("")
    lines.append("- Strict station holdout is the honest headline; random/temporal splits are easier (see baselines).")
    lines.append("- CPCB categories have discrete breakpoints; small PM₂.₅ errors can flip category labels.")
    lines.append("- Cloud cover and missing patches reduce usable samples; see cloud-bin breakdown.")
    if smoke_test:
        lines.append("- *This report was generated with `--smoke-test` (subset of folds/samples).*")
    lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")