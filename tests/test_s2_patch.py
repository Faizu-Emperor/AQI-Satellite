import numpy as np
import pytest

from aqi.satellite.s2_patch import fit_patch_2d, sample_rectangle_band_dict


def test_sample_rectangle_band_dict_reads_properties():
    payload = {"type": "Feature", "properties": {"B4": [[1.0]]}}
    assert sample_rectangle_band_dict(payload)["B4"] == [[1.0]]


def test_sample_rectangle_band_dict_flat_legacy():
    payload = {"B4": [[2.0]]}
    assert sample_rectangle_band_dict(payload)["B4"] == [[2.0]]


def test_fit_patch_2d_crop():
    arr = np.ones((130, 128), dtype=np.float32)
    out = fit_patch_2d(arr, 128, band="B4")
    assert out.shape == (128, 128)


def test_fit_patch_2d_pad():
    arr = np.ones((126, 128), dtype=np.float32)
    out = fit_patch_2d(arr, 128, band="B4")
    assert out.shape == (128, 128)


def test_fit_patch_2d_rejects_large_mismatch():
    with pytest.raises(ValueError, match="shape"):
        fit_patch_2d(np.zeros((100, 128)), 128, band="B4")