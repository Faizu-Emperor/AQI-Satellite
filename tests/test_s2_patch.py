import numpy as np
import pytest

from aqi.satellite.s2_patch import fit_patch_2d, sample_rectangle_band_dict


def test_sample_rectangle_band_dict_reads_properties():
    payload = {"type": "Feature", "properties": {"B4": [[1.0]]}}
    assert sample_rectangle_band_dict(payload)["B4"] == [[1.0]]


def test_sample_rectangle_band_dict_flat_legacy():
    payload = {"B4": [[2.0]]}
    assert sample_rectangle_band_dict(payload)["B4"] == [[2.0]]


def test_fit_patch_2d_crops_131x131_and_131x130():
    out = fit_patch_2d(np.ones((131, 131), dtype=np.float32), 128, band="B4")
    assert out.shape == (128, 128)
    out = fit_patch_2d(np.ones((131, 130), dtype=np.float32), 128, band="B4")
    assert out.shape == (128, 128)


def test_fit_patch_2d_pads_126x127():
    arr = np.ones((126, 127), dtype=np.float32)
    out = fit_patch_2d(arr, 128, band="B4")
    assert out.shape == (128, 128)
    assert out[0, 0] == 0.0
    assert out[2, 2] == 1.0


def test_fit_patch_2d_raises_100x100():
    with pytest.raises(ValueError, match="too small"):
        fit_patch_2d(np.zeros((100, 100), dtype=np.float32), 128, band="B4")