"""Blend weight learning on synthetic OOF predictions."""

from __future__ import annotations

import numpy as np

from aqi.ensemble.blend import apply_blend_weights, learn_blend_weights


def test_learn_blend_weights_recovers_dominant_model():
    rng = np.random.default_rng(42)
    n = 200
    y = np.clip(rng.normal(80, 25, size=n), 5.0, 200.0)
    pred_good = y + rng.normal(0, 3, size=n)
    pred_mid = y + rng.normal(0, 12, size=n)
    pred_bad = y + rng.normal(0, 25, size=n)
    matrix = np.column_stack([pred_good, pred_mid, pred_bad])
    weights = learn_blend_weights(y, matrix, grid_step=0.1)
    assert weights["fusion_mean"] >= weights["xgboost"]
    assert weights["xgboost"] >= weights["lightgbm"]
    blended = apply_blend_weights(matrix, weights)
    rmse_blend = float(np.sqrt(np.mean((y - blended) ** 2)))
    rmse_mid = float(np.sqrt(np.mean((y - pred_mid) ** 2)))
    assert rmse_blend < rmse_mid