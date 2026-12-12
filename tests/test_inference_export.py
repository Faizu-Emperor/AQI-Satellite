"""Stage 13: inference reload matches saved predictions."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aqi.inference import InferenceEngine


def _build_tiny_bundle(models_dir: Path) -> tuple[np.ndarray, dict[str, float]]:
    torch = pytest.importorskip("torch")
    from sklearn.impute import SimpleImputer

    from aqi.aqi_utils import breakpoints_from_config
    from aqi.data.tabular_preprocess import TabularPreprocessor
    from aqi.models.fusion import FusionModel

    feature_cols = ["t2m", "aod_047"]
    rng = np.random.default_rng(0)
    n = 40
    frame = pd.DataFrame(
        {
            "t2m": rng.normal(300, 5, n),
            "aod_047": rng.uniform(0.1, 0.8, n),
            "pm25": rng.uniform(40, 120, n),
        }
    )
    train_idx = list(range(30))
    tabular = TabularPreprocessor.fit(frame, train_idx, feature_cols)
    imp = SimpleImputer(strategy="median")
    X = imp.fit_transform(frame.iloc[train_idx][feature_cols].to_numpy(dtype=float))
    y = frame.iloc[train_idx]["pm25"].to_numpy(dtype=float)
    import xgboost as xgb

    xgb_model = xgb.XGBRegressor(n_estimators=30, max_depth=3, random_state=0)
    xgb_model.fit(X, y)
    import lightgbm as lgb

    lgb_model = lgb.LGBMRegressor(n_estimators=30, random_state=0, verbose=-1)
    lgb_model.fit(X, y)

    in_chans = 3
    model = FusionModel(
        backbone_name="resnet18",
        in_chans=in_chans,
        tabular_dim=2,
        image_embed_dim=32,
        tabular_hidden=16,
        tabular_embed_dim=16,
        fusion_hidden=16,
        dropout=0.0,
        pretrained=False,
    )
    model_config = {
        "backbone_name": "resnet18",
        "in_chans": in_chans,
        "tabular_dim": 2,
        "image_embed_dim": 32,
        "tabular_hidden": 16,
        "tabular_embed_dim": 16,
        "fusion_hidden": 16,
        "dropout": 0.0,
        "log1p_target": False,
    }
    band_mean = np.zeros(in_chans, dtype=np.float32)
    band_std = np.ones(in_chans, dtype=np.float32)
    torch.save(
        {
            "format_version": 1,
            "seeds": [0, 1],
            "export_fold": 0,
            "state_dicts": [model.state_dict(), model.state_dict()],
            "model_config": model_config,
            "band_mean": band_mean.tolist(),
            "band_std": band_std.tolist(),
            "tabular_state": tabular.state_dict(),
        },
        models_dir / "fusion_final.pt",
    )
    with (models_dir / "scaler.pkl").open("wb") as f:
        pickle.dump(tabular, f)
    xgb_model.get_booster().save_model(str(models_dir / "xgb_final.json"))
    lgb_model.booster_.save_model(str(models_dir / "lgb_final.txt"))

    metadata = {
        "format_version": 1,
        "feature_cols": feature_cols,
        "blend_weights": {"fusion_mean": 0.0, "xgboost": 1.0, "lightgbm": 0.0},
        "model_files": {
            "fusion_pt": "fusion_final.pt",
            "xgb_json": "xgb_final.json",
            "lgb_txt": "lgb_final.txt",
            "scaler_pkl": "scaler.pkl",
        },
        "tree_imputer": {"strategy": "median", "statistics": imp.statistics_.tolist()},
        "cpcb_breakpoints": list(breakpoints_from_config({})),
        "band_order": ["B4", "B3", "B2"],
        "band_mean": band_mean.tolist(),
        "band_std": band_std.tolist(),
    }
    (models_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    patch = rng.normal(0.5, 0.1, (in_chans, 32, 32)).astype(np.float32)
    tab = {"t2m": float(frame.iloc[30]["t2m"]), "aod_047": float(frame.iloc[30]["aod_047"])}

    engine = InferenceEngine(models_dir=models_dir)
    expected = engine.predict(patch, tab)
    payload = {
        "samples": [
            {
                "patch_npy": patch.tolist(),
                "tabular": tab,
                "expected_pm25": expected["pm25"],
            }
        ]
    }
    (models_dir / "regression_check.json").write_text(json.dumps(payload), encoding="utf-8")
    return patch, tab


def test_inference_reloads_within_tolerance(tmp_path: Path):
    pytest.importorskip("torch")
    patch, tab = _build_tiny_bundle(tmp_path)
    engine = InferenceEngine(models_dir=tmp_path)
    out = engine.predict(patch, tab)
    check = json.loads((tmp_path / "regression_check.json").read_text())["samples"][0]
    saved_pm25 = float(check["expected_pm25"])
    assert abs(out["pm25"] - saved_pm25) < 1e-4
    assert "aqi_category" in out
    assert out["uncertainty"] >= 0.0