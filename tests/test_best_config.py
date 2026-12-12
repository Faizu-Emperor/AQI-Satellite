from pathlib import Path
from types import SimpleNamespace

import yaml

from aqi.tune.best_config import write_best_yaml


def test_write_best_yaml_creates_file(tmp_path: Path):
    cfg = {"training": {"image_backbone": "efficientnet_b0"}, "fusion": {"image_embed_dim": 256}}
    fusion_study = SimpleNamespace(
        best_value=31.2,
        best_params={
            "image_backbone": "resnet18",
            "learning_rate_heads": 0.001,
            "learning_rate_backbone": 0.0001,
            "weight_decay": 0.0001,
            "dropout": 0.2,
            "image_embed_dim": 256,
            "tabular_embed_dim": 128,
            "fusion_hidden": 64,
            "huber_delta": 1.0,
            "augment_strength": 0.5,
            "patch_size_px": 128,
        },
        trials=[1],
    )
    out = tmp_path / "best.yaml"
    write_best_yaml(cfg, xgb_study=None, lgb_study=None, fusion_study=fusion_study, out_path=out)
    loaded = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert loaded["tuning"]["source"] == "optuna_stage_10"
    assert loaded["training"]["image_backbone"] == "resnet18"
    assert loaded["fusion"]["image_embed_dim"] == 256