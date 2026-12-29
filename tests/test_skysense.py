"""Tests for the SkySense HR Swin V2-Huge RGB encoder."""

from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

from geo_eval_harness.bands import BandCompatibilityError
from geo_eval_harness.config.flops import FlopsConfig
from geo_eval_harness.config.presets import build_model, load_model_preset
from geo_eval_harness.config.schema import ModelConfig
from geo_eval_harness.datasets.kuro_siwo import KuroSiwo
from geo_eval_harness.datasets.m_eurosat import MEurosat
from geo_eval_harness.datasets.treesatai import TreeSatAI
from geo_eval_harness.hub import load_checksums, sha256_file
from geo_eval_harness.models import SkySenseHRBench, skysense
from geo_eval_harness.models.skysense import SKYSENSE_HR_WEIGHTS
from geo_eval_harness.segmentation_lora import apply_lora
from geo_eval_harness.segmentation_probe import SegmentationProbe

_TINY_SWIN = {
    "embed_dim": 16,
    "depths": (2, 2, 6, 2),
    "num_heads": (2, 4, 8, 16),
    "window_size": 8,
    "extra_norm_every": 2,
}


@pytest.fixture
def tiny_swin(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(skysense, "_SWIN_HUGE", _TINY_SWIN)


def test_preset_declares_rgb_flops_and_checksum() -> None:
    config, preset = FlopsConfig(model=ModelConfig(name="skysense/hr")).resolve()
    assert config.input.band_configs == config.segmentation.band_configs == ["rgb"]
    assert config.input.image_size == 256
    assert preset.supports_model_normalization is True
    assert SKYSENSE_HR_WEIGHTS in load_checksums("skysense.sha256")


@pytest.mark.usefixtures("tiny_swin")
def test_band_selection_and_normalization_modes() -> None:
    with pytest.raises(BandCompatibilityError, match="red"):
        SkySenseHRBench(KuroSiwo().bands, pretrained=True)

    mean, std = torch.tensor(IMAGENET_DEFAULT_MEAN), torch.tensor(IMAGENET_DEFAULT_STD)
    # TreeSatAI mixes aerial uint8 RGB, Sentinel-2 DN, and Sentinel-1 dB; HR selects aerial RGB.
    treesatai = TreeSatAI().bands
    model_uint8 = SkySenseHRBench(treesatai, pretrained=False, normalization="model_native")
    assert model_uint8.band_indices == [3, 1, 2]
    raw_uint8 = torch.zeros(1, len(treesatai), 4, 4)
    raw_uint8[:, [3, 1, 2]] = torch.tensor([255.0, 127.5, 0.0]).view(1, 3, 1, 1)
    torch.testing.assert_close(
        model_uint8.normalize_inputs(raw_uint8)[0, :, 0, 0],
        (torch.tensor([1.0, 0.5, 0.0]) - mean) / std,
    )

    eurosat = MEurosat().bands
    raw_s2 = torch.full((1, len(eurosat), 4, 4), 1779.0)
    model_s2 = SkySenseHRBench(eurosat, pretrained=False, normalization="model_native")
    torch.testing.assert_close(model_s2.normalize_inputs(raw_s2)[0, :, 0, 0], (0.5 - mean) / std)

    model_ds = SkySenseHRBench(eurosat, pretrained=False, normalization="bandspec_zscore")
    expected_ds = torch.tensor(
        [(1779.0 - eurosat[i].mean) / eurosat[i].std for i in model_ds.band_indices]
    )
    torch.testing.assert_close(model_ds.normalize_inputs(raw_s2)[0, :, 0, 0], expected_ds)


@pytest.mark.usefixtures("tiny_swin")
def test_forward_segmentation_and_lora_gradients() -> None:
    preset = load_model_preset(ModelConfig(name="skysense/hr", kwargs={"pretrained": False}))
    bands = MEurosat().select_band_specs(MEurosat().rgb_bands)
    model = build_model(preset, bands=bands, normalization="identity")
    assert isinstance(model, SkySenseHRBench)

    with torch.inference_mode():
        for shape in ((2, 3, 256, 256), (1, 3, 224, 224), (1, 3, 64, 96)):
            assert model(torch.randn(*shape)).shape == (shape[0], 128)

    probe = SegmentationProbe(
        model, preset.segmentation.layers, num_classes=3, freeze_backbone=False, head_type="upernet"
    )
    assert probe.channels_list == [128, 64, 32, 16]
    assert probe.feature_hw_list == [(7, 7), (14, 14), (28, 28), (56, 56)]
    logits = probe(torch.randn(2, 3, 64, 96))
    assert logits.shape == (2, 3, 64, 96)
    logits.sum().backward()
    assert model.backbone.patch_embed.proj.weight.grad is not None

    assert preset.segmentation.lora_target_modules is not None
    assert len(apply_lora(model, preset.segmentation.lora_target_modules, rank=2, alpha=4.0)) == 48
    probe_lora = SegmentationProbe(
        model, preset.segmentation.layers, num_classes=3, freeze_backbone=False
    )
    probe_lora(torch.randn(1, 3, 64, 64)).sum().backward()
    lora_grads = [p.grad is not None for name, p in model.named_parameters() if "lora_" in name]
    assert lora_grads
    assert all(lora_grads)


@pytest.mark.usefixtures("tiny_swin")
def test_checkpoint_remapping_and_sha256_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bands = MEurosat().select_band_specs(MEurosat().rgb_bands)
    reference = SkySenseHRBench(bands, pretrained=False, normalization="identity").eval()
    upstream_state = {
        (
            key.replace("norm.", "norm3.", 1)
            if key.startswith("norm.")
            else key.replace("patch_embed.proj.", "patch_embed.projection.", 1)
            .replace("layers.", "stages.", 1)
            .replace(".attn.", ".attn.w_msa.")
            .replace(".mlp.fc1.", ".ffn.layers.0.")
            .replace(".mlp.fc2.", ".ffn.layers.3.")
        ): tensor
        for key, tensor in reference.backbone.state_dict().items()
    }
    upstream_state["stages.0.blocks.0.attn.w_msa.relative_coords_table"] = torch.zeros(1, 225, 2)
    upstream_state["stages.0.blocks.0.attn.w_msa.relative_position_index"] = torch.zeros(
        64, 64, dtype=torch.long
    )

    path = tmp_path / "model.safetensors"
    save_file(upstream_state, path)
    with pytest.raises(ValueError, match="SHA-256"):
        SkySenseHRBench(bands, checkpoint_path=path)

    digest = sha256_file(path)
    monkeypatch.setattr(skysense, "load_checksums", lambda _: {SKYSENSE_HR_WEIGHTS: digest})
    loaded = SkySenseHRBench(bands, checkpoint_path=path, normalization="identity").eval()
    image = torch.randn(1, 3, 64, 64, generator=torch.Generator().manual_seed(0))
    with torch.inference_mode():
        torch.testing.assert_close(loaded(image), reference(image))


@pytest.mark.slow
def test_pretrained_skysense_hr_matches_upstream() -> None:
    # BiliSakura/SkySense-transformers@eb50219, SkySenseSwinV2Model mean-pooled output.
    preset = load_model_preset(ModelConfig(name="skysense/hr"))
    bands = MEurosat().select_band_specs(MEurosat().rgb_bands)
    model = build_model(preset, bands=bands, normalization="identity").eval()
    image = torch.randn(1, 3, 256, 256, generator=torch.Generator().manual_seed(7))
    with torch.inference_mode():
        out = model(image)
    assert out.shape == (1, 2816)
    expected = torch.tensor([-0.0085686, -0.4886994, -1.1411662, 1.2946806, -0.6941177, 0.2291189])
    torch.testing.assert_close(out[0, :6], expected, atol=1e-4, rtol=1e-4)
    probe = SegmentationProbe(model, preset.segmentation.layers, num_classes=3)
    assert probe.channels_list == [2816, 1408, 704, 352]
