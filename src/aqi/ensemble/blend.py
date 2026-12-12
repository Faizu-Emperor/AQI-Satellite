"""Learn convex blend weights from out-of-fold validation predictions."""

from __future__ import annotations

import numpy as np

from aqi.eval.metrics import regression_metrics

MODEL_ORDER = ("fusion_mean", "xgboost", "lightgbm")


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def learn_blend_weights(
    y_true: np.ndarray,
    pred_matrix: np.ndarray,
    *,
    grid_step: float = 0.05,
) -> dict[str, float]:
    """Non-negative weights summing to 1 that minimize RMSE on OOF validation."""
    y_true = np.asarray(y_true, dtype=float)
    pred_matrix = np.asarray(pred_matrix, dtype=float)
    if pred_matrix.ndim != 2 or pred_matrix.shape[0] != y_true.shape[0]:
        raise ValueError("pred_matrix must be (n_samples, n_models)")
    n_models = pred_matrix.shape[1]
    if n_models == 1:
        return {MODEL_ORDER[0]: 1.0}

    step = max(0.01, float(grid_step))
    best_rmse = float("inf")
    best_w = np.ones(n_models, dtype=float) / n_models

    grid = np.arange(0.0, 1.0 + step * 0.5, step)
    if n_models == 2:
        for w0 in grid:
            w1 = 1.0 - w0
            if w1 < -1e-9:
                continue
            w = np.array([w0, w1], dtype=float)
            pred = pred_matrix @ w
            rmse = _rmse(y_true, pred)
            if rmse < best_rmse:
                best_rmse = rmse
                best_w = w
    else:
        for w0 in grid:
            for w1 in grid:
                w2 = 1.0 - w0 - w1
                if w2 < -1e-9:
                    continue
                w = np.array([w0, w1, w2], dtype=float)
                pred = pred_matrix @ w
                rmse = _rmse(y_true, pred)
                if rmse < best_rmse:
                    best_rmse = rmse
                    best_w = w

    names = MODEL_ORDER[:n_models]
    return {name: float(w) for name, w in zip(names, best_w)}


def apply_blend_weights(pred_matrix: np.ndarray, weights: dict[str, float]) -> np.ndarray:
    names = MODEL_ORDER[: pred_matrix.shape[1]]
    w = np.array([weights[name] for name in names], dtype=float)
    return pred_matrix @ w