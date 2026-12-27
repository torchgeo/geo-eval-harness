"""Tests for NanoGeoViTBench."""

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


def test_nanogeovit_forward_shape() -> None:
    model = NanoGeoViTBench(bands=_rgb_bands(), pretrained=False)
    x = torch.randn(2, 3, 64, 64)
    out = model(x)
    assert out.shape == (2, 128)
    assert torch.isfinite(out).all()


@pytest.mark.slow
def test_nanogeovit_pinned_weights_download() -> None:
    model = NanoGeoViTBench(bands=_rgb_bands(), pretrained=True)
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (1, 128)
    assert torch.isfinite(out).all()
