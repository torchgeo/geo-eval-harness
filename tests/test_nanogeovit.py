"""Tests for NanoGeoViTBench (multimodal, multi-resolution)."""

import pytest
import torch

from geo_eval_harness.bands import BandSpec
from geo_eval_harness.models.nanogeovit import NanoGeoViTBench


def _rgb_bands() -> list[BandSpec]:
    return [
        BandSpec(name="red", source_name="B04", sensor="s2", mean=0.5, std=0.5, min=0.0, max=1.0),
        BandSpec(name="green", source_name="B03", sensor="s2", mean=0.5, std=0.5, min=0.0, max=1.0),
        BandSpec(name="blue", source_name="B02", sensor="s2", mean=0.5, std=0.5, min=0.0, max=1.0),
    ]


def _s2_sar_bands() -> list[BandSpec]:
    return [
        *_rgb_bands(),
        BandSpec(name="nir", source_name="B08", sensor="s2", mean=0.5, std=0.5, min=0.0, max=1.0),
        BandSpec(name="vh", source_name="VH", sensor="s1", mean=-16.0, std=5.0, min=-35.0, max=0.0),
        BandSpec(name="vv", source_name="VV", sensor="s1", mean=-10.0, std=5.0, min=-30.0, max=5.0),
    ]


def test_nanogeovit_rgb_and_multimodal_shapes() -> None:
    rgb_model = NanoGeoViTBench(bands=_rgb_bands(), pretrained=False)
    out_64 = rgb_model(torch.randn(2, 3, 64, 64))
    out_128 = rgb_model(torch.randn(2, 3, 128, 128))
    assert out_64.shape == (2, 128)
    assert out_128.shape == (2, 128)
    assert torch.isfinite(out_64).all()
    assert torch.isfinite(out_128).all()

    mm_model = NanoGeoViTBench(bands=_s2_sar_bands(), pretrained=False)
    out_mm = mm_model(torch.randn(2, 6, 64, 64))
    assert out_mm.shape == (2, 128)
    assert torch.isfinite(out_mm).all()


@pytest.mark.slow
def test_nanogeovit_pinned_weights_download() -> None:
    model = NanoGeoViTBench(bands=_rgb_bands(), pretrained=True)
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (1, 128)
    assert torch.isfinite(out).all()
