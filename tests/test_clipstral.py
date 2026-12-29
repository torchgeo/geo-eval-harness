"""Clipstral vision encoder preset and readout tests."""

from functools import partial
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from timm.data.constants import OPENAI_CLIP_MEAN, OPENAI_CLIP_STD

from geo_eval_harness.bands import BandCompatibilityError
from geo_eval_harness.config.flops import FlopsConfig
from geo_eval_harness.config.presets import build_model, load_model_preset
from geo_eval_harness.config.schema import ModelConfig
from geo_eval_harness.datasets.m_eurosat import MEurosat
from geo_eval_harness.hub import load_checksums, sha256_file
from geo_eval_harness.models import ClipstralBench
from geo_eval_harness.models.clipstral import ClipstralVisionEncoder


def test_clipstral_preset_declares_rgb_and_checksum() -> None:
    config, preset = FlopsConfig(model=ModelConfig(name="clipstral")).resolve()
    assert config.input.band_configs == config.segmentation.band_configs == ["rgb"]
    assert preset.target == "geo_eval_harness.models.ClipstralBench"
    assert "model.safetensors" in load_checksums("clipstral.sha256")


def test_clipstral_loads_only_vision_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    small = partial(
        ClipstralVisionEncoder,
        patch_size=4,
        spatial_merge_size=2,
        vision_dim=32,
        projection_dim=16,
        num_layers=1,
        num_heads=2,
        head_dim=16,
        intermediate_size=64,
    )
    monkeypatch.setattr("geo_eval_harness.models.clipstral.ClipstralVisionEncoder", small)
    preset = load_model_preset(ModelConfig(name="clipstral"))
    bench = MEurosat()
    bands = bench.select_band_specs(bench.rgb_bands)
    reference = build_model(preset, bands=bands, pretrained=False)
    tensors = {f"vision_model.{k}": v for k, v in reference.backbone.state_dict().items()}
    tensors["text_model.embed.weight"] = torch.zeros(4, 4)
    path = tmp_path / "model.safetensors"
    save_file(tensors, str(path))
    checksums = {"model.safetensors": sha256_file(path)}
    monkeypatch.setattr("geo_eval_harness.models.clipstral.load_checksums", lambda _: checksums)

    loaded = build_model(preset, bands=bands, checkpoint_path=str(path))
    assert isinstance(loaded, ClipstralBench)
    with torch.inference_mode():
        images = torch.ones(2, 3, 16, 16)
        out = loaded(images)
        assert out.shape == (2, 16)
        torch.testing.assert_close(out, reference(images))
        torch.testing.assert_close(out.norm(dim=-1), torch.ones(2))


def test_clipstral_rgb_validation_and_grid_check(monkeypatch: pytest.MonkeyPatch) -> None:
    small = partial(
        ClipstralVisionEncoder,
        patch_size=14,
        spatial_merge_size=2,
        vision_dim=32,
        projection_dim=16,
        num_layers=1,
        num_heads=2,
        head_dim=16,
        intermediate_size=64,
    )
    monkeypatch.setattr("geo_eval_harness.models.clipstral.ClipstralVisionEncoder", small)
    preset = load_model_preset(ModelConfig(name="clipstral", kwargs={"pretrained": False}))
    bench = MEurosat()
    bands = bench.select_band_specs(bench.rgb_bands)
    with pytest.raises(BandCompatibilityError, match="--bands rgb"):
        build_model(preset, bands=bands[::-1])

    model = build_model(preset, bands=bands, normalization="model_native")
    images = torch.full((1, 3, 28, 28), 1779.0)
    normalized = model.normalize_inputs(images)
    expected = (0.5 - torch.tensor(OPENAI_CLIP_MEAN)) / torch.tensor(OPENAI_CLIP_STD)
    torch.testing.assert_close(normalized[0, :, 0, 0], expected)

    with pytest.raises(ValueError, match="divisible by 28"):
        model(torch.zeros(1, 3, 30, 30))
