"""SHAP explanations for tabular XGBoost component."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def fit_xgb_for_explain(
    frame: pd.DataFrame,
    feature_cols: list[str],
    train_idx: list[int],
    cfg: dict[str, Any],
):
    from sklearn.impute import SimpleImputer

    from aqi.ensemble.tabular_models import xgboost_params

    imputer = SimpleImputer(strategy="median")
    X = imputer.fit_transform(frame.iloc[train_idx][feature_cols].to_numpy(dtype=float))
    y = frame.iloc[train_idx]["pm25"].to_numpy(dtype=float)
    import xgboost as xgb

    model = xgb.XGBRegressor(**xgboost_params(cfg))
    model.fit(X, y)
    return model, imputer


def xgb_gain_importance(model, feature_cols: list[str]) -> pd.Series:
    scores = model.get_booster().get_score(importance_type="gain")
    mapped = {feature_cols[int(k[1:])] if k.startswith("f") else k: v for k, v in scores.items()}
    return pd.Series(mapped, dtype=float).reindex(feature_cols).fillna(0.0)


def save_shap_summary(
    model,
    imputer,
    frame: pd.DataFrame,
    feature_cols: list[str],
    sample_idx: list[int],
    out_path: Path,
) -> Path | None:
    try:
        import shap
    except ImportError:
        return None

    X = imputer.transform(frame.iloc[sample_idx][feature_cols].to_numpy(dtype=float))
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    shap.summary_plot(shap_values, X, feature_names=feature_cols, show=False, max_display=25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    return out_path