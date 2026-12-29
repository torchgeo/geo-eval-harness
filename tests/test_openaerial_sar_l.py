"""OpenAerial-SAR-L offline and released-checkpoint tests."""

import os
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from geo_eval_harness.bands import BandCompatibilityError
from geo_eval_harness.config.presets import build_model, load_model_preset
from geo_eval_harness.config.schema import ModelConfig
from geo_eval_harness.datasets.eurosat import EuroSATSpatial
from geo_eval_harness.datasets.eurosat_sar import EuroSATSAR
from geo_eval_harness.hub import fetch_pinned_file, load_checksums
from geo_eval_harness.models.openaerial_sar_l import REPO, REVISION, OpenAerialSARLargeBench


def test_embedding() -> None:
    preset = load_model_preset(ModelConfig(name="openaerial_sar_l", kwargs={"pretrained": False}))
    bands = EuroSATSAR().resolve_band_specs("all")
    for invalid in (bands[::-1], EuroSATSpatial().resolve_band_specs("rgb")):
        with pytest.raises(BandCompatibilityError):
            build_model(preset, bands=invalid)
    model = build_model(preset, bands=bands, normalization="model_native").eval()
    with torch.inference_mode():
        y = model(torch.randn(2, 2, 224, 224))
    assert y.shape == (2, 1344)
    assert model.effective_normalization == "model_native"
    torch.testing.assert_close(y[:, :768].norm(dim=1), torch.ones(2))
    torch.testing.assert_close(y[:, 768:].norm(dim=1), torch.full((2,), 0.5))


@pytest.mark.slow
def test_parity() -> None:
    folder = os.environ.get("SAR_L_LOCAL")
    name = "reference.safetensors"
    digest = load_checksums("openaerial_sar_l.sha256")[name]
    ref = fetch_pinned_file(
        REPO, name, REVISION, digest, local_path=Path(folder) / name if folder is not None else None
    )
    model = OpenAerialSARLargeBench(
        EuroSATSAR().resolve_band_specs("all"),
        local_path=str(Path(folder) / "model.safetensors") if folder is not None else None,
    ).eval()
    with torch.inference_mode():
        y = model(torch.linspace(-38, 5, 2 * 224 * 224).reshape(1, 2, 224, 224))
    torch.testing.assert_close(y, load_file(str(ref))["embedding"], rtol=1e-4, atol=1e-5)
