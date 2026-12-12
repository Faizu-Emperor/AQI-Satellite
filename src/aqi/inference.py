"""Load exported models and run predictions (shared with the web app)."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from aqi.aqi_utils import pm25_to_category
from aqi.config import load_config, repo_root
from aqi.data.patches import load_patch_npy
from aqi.data.tabular_preprocess import TabularPreprocessor
from aqi.ensemble.blend import MODEL_ORDER, apply_blend_weights

_DEFAULT_ENGINE: "InferenceEngine | None" = None


class InferenceEngine:
    """Loads Stage 13 artifacts from ``models/``."""

    def __init__(self, *, models_dir: Path | None = None, metadata_path: Path | None = None) -> None:
        import torch

        root = repo_root()
        self.models_dir = Path(models_dir or root / "models")
        meta_path = metadata_path or self.models_dir / "metadata.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing metadata: {meta_path}")
        self.metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        self.feature_cols: list[str] = list(self.metadata["feature_cols"])
        self.blend_weights: dict[str, float] = dict(self.metadata.get("blend_weights") or {})

        fusion_path = self.models_dir / self.metadata["model_files"]["fusion_pt"]
        fusion_payload = torch.load(fusion_path, map_location="cpu", weights_only=False)
        self.log1p_target = bool(fusion_payload.get("model_config", {}).get("log1p_target", False))
        self.band_mean = np.asarray(fusion_payload["band_mean"], dtype=np.float32)
        self.band_std = np.asarray(fusion_payload["band_std"], dtype=np.float32)
        self.model_config = fusion_payload["model_config"]
        self.state_dicts = fusion_payload["state_dicts"]

        scaler_path = self.models_dir / self.metadata["model_files"]["scaler_pkl"]
        with scaler_path.open("rb") as f:
            self.tabular: TabularPreprocessor = pickle.load(f)

        import lightgbm as lgb
        import xgboost as xgb

        self.xgb = xgb.Booster()
        self.xgb.load_model(str(self.models_dir / self.metadata["model_files"]["xgb_json"]))
        self.lgb = lgb.Booster(model_file=str(self.models_dir / self.metadata["model_files"]["lgb_txt"]))

        tree_imp = self.metadata.get("tree_imputer") or {}
        self._tree_medians = np.asarray(tree_imp.get("statistics", []), dtype=float)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._fusion_models = self._build_fusion_models()

    def _build_fusion_models(self) -> list[Any]:
        import torch

        from aqi.models.fusion import FusionModel

        cfg = self.model_config
        models: list[FusionModel] = []
        for state in self.state_dicts:
            model = FusionModel(
                backbone_name=cfg["backbone_name"],
                in_chans=int(cfg["in_chans"]),
                tabular_dim=int(cfg["tabular_dim"]),
                image_embed_dim=int(cfg["image_embed_dim"]),
                tabular_hidden=int(cfg["tabular_hidden"]),
                tabular_embed_dim=int(cfg["tabular_embed_dim"]),
                fusion_hidden=int(cfg["fusion_hidden"]),
                dropout=float(cfg["dropout"]),
                predict_no2=False,
                predict_aqi_category=False,
                modality_dropout_p=0.0,
                pretrained=False,
            )
            model.load_state_dict(state)
            model.eval()
            model.to(self.device)
            models.append(model)
        return models

    def _coerce_tabular(self, tabular_features: Any) -> np.ndarray:
        if isinstance(tabular_features, dict):
            return np.array([float(tabular_features.get(c, np.nan)) for c in self.feature_cols], dtype=float)
        arr = np.asarray(tabular_features, dtype=float).reshape(-1)
        if arr.shape[0] != len(self.feature_cols):
            raise ValueError(f"tabular_features length {arr.shape[0]} != {len(self.feature_cols)}")
        return arr

    def _impute_trees(self, values: np.ndarray) -> np.ndarray:
        out = values.copy()
        for i, v in enumerate(out):
            if not np.isfinite(v):
                out[i] = self._tree_medians[i] if i < len(self._tree_medians) else 0.0
        return out.reshape(1, -1)

    def _coerce_patch(self, patch: Any) -> np.ndarray:
        if isinstance(patch, (str, Path)):
            patch = load_patch_npy(Path(patch))
        arr = np.asarray(patch, dtype=np.float32)
        if arr.ndim != 3:
            raise ValueError("patch must be (C, H, W)")
        return (arr - self.band_mean[:, None, None]) / self.band_std[:, None, None]

    def predict(self, patch: Any, tabular_features: Any) -> dict[str, Any]:
        import torch

        tab_raw = self._coerce_tabular(tabular_features)
        tab_tree = self._impute_trees(tab_raw)
        import xgboost as xgb

        dmat = xgb.DMatrix(tab_tree, feature_names=self.feature_cols)
        pred_xgb = float(self.xgb.predict(dmat)[0])
        pred_lgb = float(self.lgb.predict(tab_tree)[0])

        tab_nn = self.tabular.transform_row(tab_raw)
        img = self._coerce_patch(patch)
        img_t = torch.from_numpy(img).unsqueeze(0).to(self.device)
        tab_t = torch.from_numpy(tab_nn).unsqueeze(0).to(self.device)

        seed_preds: list[float] = []
        with torch.no_grad():
            for model in self._fusion_models:
                out = model(img_t, tab_t, training=False)["pm25"]
                val = float(out.detach().cpu().numpy().reshape(-1)[0])
                if self.log1p_target:
                    val = float(np.expm1(val))
                seed_preds.append(val)
        pred_fusion = float(np.mean(seed_preds))
        uncertainty = float(np.std(seed_preds)) if len(seed_preds) > 1 else 0.0

        names = MODEL_ORDER
        weights = self.blend_weights
        if not weights:
            weights = {names[0]: 1.0, names[1]: 0.0, names[2]: 0.0}
        matrix = np.array([[pred_fusion, pred_xgb, pred_lgb]], dtype=float)
        pm25 = float(apply_blend_weights(matrix, weights)[0])
        pm25 = max(0.0, pm25)
        return {
            "pm25": pm25,
            "aqi_category": pm25_to_category(pm25),
            "uncertainty": uncertainty,
        }


def get_engine(config_path: str | None = None) -> InferenceEngine:
    global _DEFAULT_ENGINE
    if _DEFAULT_ENGINE is None:
        cfg = load_config(config_path) if config_path else load_config()
        _DEFAULT_ENGINE = InferenceEngine(models_dir=Path(cfg["paths"]["models_dir"]))
    return _DEFAULT_ENGINE


def predict(patch: Any, tabular_features: Any, config_path: str | None = None) -> dict[str, Any]:
    """
    Return dict with pm25, aqi_category, and uncertainty (fusion seed std).

    ``patch``: (C, H, W) numpy array or path to ``.npy``.
    ``tabular_features``: dict keyed by feature name or float vector in metadata order.
    """
    return get_engine(config_path).predict(patch, tabular_features)