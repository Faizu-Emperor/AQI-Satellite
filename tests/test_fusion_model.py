import pytest

torch = pytest.importorskip("torch")

from aqi.models.fusion import FusionModel


def test_fusion_forward_shapes():
    model = FusionModel(
        backbone_name="resnet18",
        in_chans=5,
        tabular_dim=20,
        predict_no2=True,
        predict_aqi_category=True,
        modality_dropout_p=0.0,
        pretrained=False,
    )
    img = torch.randn(2, 5, 32, 32)
    tab = torch.randn(2, 20)
    out = model(img, tab, training=True)
    assert out["pm25"].shape == (2,)
    assert out["no2"].shape == (2,)
    assert out["aqi_logits"].shape == (2, 6)