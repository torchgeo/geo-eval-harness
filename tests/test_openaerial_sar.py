"""OpenAerial-SAR-T preset, input, and checkpoint contracts."""

import pytest
import timm
import torch
from safetensors.torch import load_file

from geo_eval_harness.bands import BandCompatibilityError
from geo_eval_harness.config.presets import build_model, load_model_preset
from geo_eval_harness.config.schema import ModelConfig
from geo_eval_harness.datasets.eurosat import EuroSATSpatial
from geo_eval_harness.datasets.eurosat_sar import EuroSATSAR
from geo_eval_harness.hub import fetch_pinned_file, load_checksums
from geo_eval_harness.models.openaerial_sar import (
    OPENAERIAL_SAR_REPO,
    OPENAERIAL_SAR_REVISION,
    OpenAerialSARBench,
)


def test_preset_embedding_and_rejected_bands() -> None:
    preset = load_model_preset(ModelConfig(name="openaerial_sar_t", kwargs={"pretrained": False}))
    bands = EuroSATSAR().resolve_band_specs("all")
    with pytest.raises(BandCompatibilityError, match="VV and VH"):
        build_model(preset, bands=list(reversed(bands)))
    with pytest.raises(BandCompatibilityError):
        build_model(preset, bands=EuroSATSpatial().resolve_band_specs("rgb"))

    model = build_model(preset, bands=bands, normalization="model_native").eval()
    with torch.no_grad():
        features = model(torch.full((2, 2, 224, 224), -12.0))
    assert features.shape == (2, 576)
    assert model.effective_normalization == "model_native"


@pytest.mark.slow
@torch.no_grad()
def test_released_weights_match_upstream_encoder() -> None:
    model = OpenAerialSARBench(EuroSATSAR().resolve_band_specs("all")).eval()
    digest = load_checksums("openaerial_sar.sha256")["model.safetensors"]
    state = load_file(
        fetch_pinned_file(OPENAERIAL_SAR_REPO, "model.safetensors", OPENAERIAL_SAR_REVISION, digest)
    )

    # Reproduce the released Student.forward independently of the harness wrapper.
    encoder = timm.create_model(
        "convnext_femto", pretrained=False, in_chans=2, features_only=True, out_indices=(2, 3)
    ).eval()
    encoder.load_state_dict(
        {k.removeprefix("backbone."): v for k, v in state.items() if k.startswith("backbone.")}
    )
    db = torch.linspace(-32, 0, 2 * 224 * 224).reshape(1, 2, 224, 224)
    maps = encoder((db - state["mean"]) / state["std"])
    pooled = [
        torch.nn.functional.layer_norm(
            x.mean((2, 3)), (x.shape[1],), state[f"norms.{i}.weight"], state[f"norms.{i}.bias"]
        )
        for i, x in enumerate(maps)
    ]
    expected = torch.cat(pooled, dim=1)
    assert expected.shape == (1, 576)
    torch.testing.assert_close(model(db), expected)
