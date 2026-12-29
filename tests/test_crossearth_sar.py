"""Tests for CrossEarth-SAR physics-guided sparse MoE ViT encoders."""

from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

from geo_eval_harness.bands import BandCompatibilityError, BandSpec
from geo_eval_harness.config.flops import FlopsConfig
from geo_eval_harness.config.presets import build_model, load_model_preset
from geo_eval_harness.config.schema import ModelConfig
from geo_eval_harness.datasets.benv2 import BENV2
from geo_eval_harness.datasets.bright_post_sar import BRIGHTPostSARRGB
from geo_eval_harness.datasets.caffe import CaFFe
from geo_eval_harness.datasets.kuro_siwo import KuroSiwo
from geo_eval_harness.datasets.m_eurosat import MEurosat
from geo_eval_harness.datasets.m_so2sat import MSo2Sat
from geo_eval_harness.datasets.openearthmap_sar import OpenEarthMapSAR
from geo_eval_harness.datasets.pastis import PASTIS
from geo_eval_harness.datasets.sen1floods11 import Sen1Floods11S1
from geo_eval_harness.errors import UnsupportedNormalizationError
from geo_eval_harness.hub import load_checksums, sha256_file
from geo_eval_harness.models import CrossEarthSARBench, crossearth_sar
from geo_eval_harness.segmentation_lora import apply_lora
from geo_eval_harness.segmentation_probe import SegmentationProbe

_TINY_VARIANTS = {
    "vit_s": crossearth_sar._VariantSpec("crossearthsar_vits.safetensors", 16, 12, 2, 3),
    "vit_b": crossearth_sar._VariantSpec("crossearthsar_vitb.safetensors", 24, 12, 3, 3),
    "vit_l": crossearth_sar._VariantSpec("crossearthsar_vitl.safetensors", 32, 24, 4, 3),
}


@pytest.fixture
def tiny_variants(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(crossearth_sar, "_VARIANTS", _TINY_VARIANTS)
    monkeypatch.setattr(crossearth_sar, "_NATIVE_SIZE", 64)


def test_presets_declare_sar_flops_and_checksums() -> None:
    checksums = load_checksums("crossearth_sar.sha256")
    for variant, spec in crossearth_sar._VARIANTS.items():
        config, preset = FlopsConfig(model=ModelConfig(name=f"crossearth_sar/{variant}")).resolve()
        assert config.input.band_source == "kuro_siwo"
        assert config.input.band_configs == config.segmentation.band_configs == ["all"]
        assert preset.supports_model_normalization is True
        assert spec.filename in checksums
        segmentation = load_model_preset(ModelConfig(name=f"crossearth_sar/{variant}")).segmentation
        assert (segmentation.amp, segmentation.cache_dtype) == ("off", "float32")

    bands = OpenEarthMapSAR().bands
    with pytest.raises(ValueError, match="Unknown CrossEarth-SAR variant"):
        CrossEarthSARBench(bands, variant="vit_huge", pretrained=False)
    with pytest.raises(ValueError, match="pool must be one of"):
        CrossEarthSARBench(bands, variant="vit_s", pool="max", pretrained=False)


@pytest.mark.usefixtures("tiny_variants")
def test_band_selection_and_normalization_modes() -> None:
    with pytest.raises(BandCompatibilityError, match="requires SAR bands"):
        CrossEarthSARBench(MEurosat().bands, variant="vit_s", pretrained=False)
    with pytest.raises(BandCompatibilityError, match="accepts 1 to 3 SAR bands"):
        CrossEarthSARBench(MSo2Sat().bands, variant="vit_s", pretrained=False)
    with pytest.raises(UnsupportedNormalizationError, match="8-bit"):
        CrossEarthSARBench(
            KuroSiwo().bands, variant="vit_s", pretrained=False, normalization="model_native"
        )
    with pytest.raises(UnsupportedNormalizationError, match="8-bit"):
        CrossEarthSARBench(
            Sen1Floods11S1().bands, variant="vit_s", pretrained=False, normalization="model_native"
        )

    mean, std = torch.tensor(IMAGENET_DEFAULT_MEAN), torch.tensor(IMAGENET_DEFAULT_STD)
    oem = CrossEarthSARBench(
        OpenEarthMapSAR().bands, variant="vit_s", pretrained=False, normalization="model_native"
    )
    raw_oem = torch.full((1, 1, 4, 4), 127.5)
    torch.testing.assert_close(oem.normalize_inputs(raw_oem)[0, :, 0, 0], (0.5 - mean) / std)

    unit_sar = [BandSpec("sar", "sar", "sar", mean=0.5, std=0.2, min=0.0, max=1.0)]
    unit_model = CrossEarthSARBench(
        unit_sar, variant="vit_s", pretrained=False, normalization="model_native"
    )
    torch.testing.assert_close(
        unit_model.normalize_inputs(torch.full((1, 1, 4, 4), 0.5))[0, :, 0, 0], (0.5 - mean) / std
    )

    # BENV2 declares vh before vv; CrossEarth-SAR orders vv, vh, then mean.
    benv2 = BENV2().bands
    benv2_model = CrossEarthSARBench(
        benv2, variant="vit_s", pretrained=False, normalization="identity"
    )
    assert [benv2[i].name for i in benv2_model.band_indices] == ["vv", "vh"]
    x_benv2 = torch.zeros(1, len(benv2), 4, 4)
    x_benv2[:, benv2_model.band_indices[0]] = 2.0
    x_benv2[:, benv2_model.band_indices[1]] = 6.0
    torch.testing.assert_close(
        benv2_model.normalize_inputs(x_benv2)[0, :, 0, 0], torch.tensor([2.0, 6.0, 4.0])
    )

    # PASTIS has ascending and descending S1; s1_asc takes priority as 3 channels.
    pastis = PASTIS().bands
    pastis_model = CrossEarthSARBench(
        pastis, variant="vit_s", pretrained=False, normalization="identity"
    )
    assert [pastis[i].name for i in pastis_model.band_indices] == [
        "vv_asc",
        "vh_asc",
        "vv_vh_asc",
    ]
    assert pastis_model.normalize_inputs(torch.ones(1, len(pastis), 4, 4)).shape == (1, 3, 4, 4)

    # 3-channel grayscale SAR datasets pass through cleanly.
    for dataset in (CaFFe(), BRIGHTPostSARRGB()):
        gray = CrossEarthSARBench(
            dataset.bands, variant="vit_s", pretrained=False, normalization="model_native"
        )
        assert gray.band_indices == [0, 1, 2]
        assert gray.normalize_inputs(torch.full((1, 3, 4, 4), 255.0)).shape == (1, 3, 4, 4)


@pytest.mark.usefixtures("tiny_variants")
def test_forward_pooling_segmentation_and_lora_gradients() -> None:
    preset = load_model_preset(
        ModelConfig(name="crossearth_sar/vit_s", kwargs={"pretrained": False})
    )
    model = build_model(preset, bands=KuroSiwo().bands, normalization="bandspec_zscore")
    assert isinstance(model, CrossEarthSARBench)

    with pytest.raises(ValueError, match="multiples of 16"):
        model(torch.randn(1, 3, 50, 50))

    with torch.inference_mode():
        # Exercises native 64x64 pos_embed fast path, interpolated 32x32, and rectangular 64x96.
        for shape in ((2, 3, 64, 64), (1, 3, 32, 32), (1, 3, 64, 96)):
            assert model(torch.randn(*shape)).shape == (shape[0], 16)
        batch = torch.randn(2, 3, 32, 32, generator=torch.Generator().manual_seed(0))
        torch.testing.assert_close(model(batch)[:1], model(batch[:1]))
        torch.testing.assert_close(model(batch)[1:], model(batch[1:]))

    cls_model = CrossEarthSARBench(
        OpenEarthMapSAR().bands, variant="vit_s", pool="both", pretrained=False
    )
    with torch.inference_mode():
        assert cls_model(torch.randn(1, 1, 32, 32)).shape == (1, 32)

    probe = SegmentationProbe(
        model,
        preset.segmentation.layers,
        num_classes=3,
        freeze_backbone=False,
        head_type="upernet",
        neck="vit",
    )
    assert probe.channels_list == [16, 16, 16, 16]
    logits = probe(torch.randn(2, 3, 64, 96))
    assert logits.shape == (2, 3, 64, 96)
    logits.sum().backward()
    assert model.backbone.patch_embed.proj.weight.grad is not None
    assert model.backbone.blocks[0].mlp.router.weight.grad is not None

    assert preset.segmentation.lora_target_modules is not None
    adapted = apply_lora(model, preset.segmentation.lora_target_modules, rank=2, alpha=4.0)
    assert len(adapted) == 24
    probe_lora = SegmentationProbe(
        model, preset.segmentation.layers, num_classes=3, freeze_backbone=False
    )
    probe_lora(torch.randn(1, 3, 64, 64)).sum().backward()
    lora_grads = [p.grad is not None for name, p in model.named_parameters() if "lora_" in name]
    assert lora_grads
    assert all(lora_grads)


@pytest.mark.usefixtures("tiny_variants")
def test_checkpoint_loading_and_sha256_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bands = OpenEarthMapSAR().bands
    reference = CrossEarthSARBench(
        bands, variant="vit_s", pretrained=False, normalization="identity"
    ).eval()

    path = tmp_path / "crossearthsar_vits.safetensors"
    save_file(reference.backbone.state_dict(), path)

    with pytest.raises(ValueError, match="SHA-256"):
        CrossEarthSARBench(bands, variant="vit_s", checkpoint_path=path)

    digest = sha256_file(path)
    monkeypatch.setattr(
        crossearth_sar, "load_checksums", lambda _: {"crossearthsar_vits.safetensors": digest}
    )
    loaded = CrossEarthSARBench(
        bands, variant="vit_s", checkpoint_path=path, normalization="identity"
    ).eval()
    image = torch.randn(1, 1, 64, 64, generator=torch.Generator().manual_seed(3))
    with torch.inference_mode():
        torch.testing.assert_close(loaded(image), reference(image))


@pytest.mark.slow
def test_pretrained_crossearth_sar_vits_matches_upstream() -> None:
    # VisionXLab/CrossEarth-SAR@6932827, conquer997/CrossEarth-SAR@9968a5a crossearthsar_vits.pth.
    preset = load_model_preset(ModelConfig(name="crossearth_sar/vit_s"))
    model = build_model(preset, bands=OpenEarthMapSAR().bands, normalization="model_native").eval()
    image = torch.rand(1, 1, 224, 224, generator=torch.Generator().manual_seed(7)) * 255.0
    with torch.inference_mode():
        out = model(image)
    assert out.shape == (1, 384)
    expected = torch.tensor([-1.1612117, -0.8250221, -0.6291282, 0.3558213, -1.0402895, 0.6624886])
    torch.testing.assert_close(out[0, :6], expected, atol=1e-4, rtol=1e-4)
    probe = SegmentationProbe(model, preset.segmentation.layers, num_classes=3)
    assert probe.channels_list == [384, 384, 384, 384]
