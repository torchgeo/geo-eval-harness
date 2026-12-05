"""Offline unit tests and upstream numerical parity check for RAMEN."""

from pathlib import Path
from typing import Any

import pytest
import torch

from geo_eval_harness.bands import BandCompatibilityError, BandSpec
from geo_eval_harness.config.flops import FlopsConfig
from geo_eval_harness.config.presets import build_model, load_model_preset, resolve_run_config
from geo_eval_harness.config.run import RunConfig
from geo_eval_harness.config.schema import ModelConfig
from geo_eval_harness.datasets import get_bench_dataset_class
from geo_eval_harness.hub import sha256_file
from geo_eval_harness.models import RamenBench, ramen
from geo_eval_harness.segmentation_lora import apply_lora
from geo_eval_harness.segmentation_probe import SegmentationProbe

TINY = {"embed_dim": 32, "depth": 2, "num_heads": 2}
RELEASED = dict(ramen._ARCH)


@pytest.fixture(autouse=True)
def tiny_arch(monkeypatch: pytest.MonkeyPatch) -> None:
    for key, value in TINY.items():
        monkeypatch.setitem(ramen._ARCH, key, value)


def _bands(
    names: list[str],
    sensor: str = "s2",
    unit: str | None = None,
    wavelength_um: float | None = None,
) -> list[BandSpec]:
    return [
        BandSpec(sensor, n, n.upper(), 0.0, 1.0, -1.0, 1.0, wavelength_um=wavelength_um, unit=unit)
        for n in names
    ]


def _model(bands: list[BandSpec], **kwargs: Any) -> RamenBench:
    return RamenBench(bands, pretrained=False, normalization="identity", **kwargs).eval()


def test_band_routing_and_order_invariance() -> None:
    bands = (
        _bands(["b02", "b8a", "swir_2"], wavelength_um=0.5)
        + _bands(["red"], sensor="aerial", wavelength_um=0.65)
        + _bands(["vv_asc"], sensor="s1_asc", unit="db")
        + _bands(["vh_desc"], sensor="s1_desc", unit="db")
    )
    assert ramen._route_bands(bands) == [
        ([0, 1, 2], (490.0, 865.0, 2190.0)),
        ([3], (650.0,)),
        ([4], ("asc_vv",)),
        ([5], ("des_vh",)),
    ]
    names = ["b02", "b03", "b04", "b08"]
    ordered, shuffled = _model(_bands(names)), _model(_bands(names[::-1]))
    shuffled.load_state_dict(ordered.state_dict())
    images = torch.randn(2, len(names), 64, 64)
    with torch.no_grad():
        assert torch.allclose(ordered(images), shuffled(images.flip(1)), atol=1e-5)


@pytest.mark.parametrize(
    ("bands", "message"),
    [
        (_bands(["vv", "vh"], sensor="sar", unit="linear_power"), "dB"),
        (_bands(["vv"], sensor="s1"), "dB"),
        (_bands(["vv_vh_asc"], sensor="s1_asc", unit="db"), "VV, VH, HV, or HH"),
        (_bands(["dem"], sensor="elevation"), "no mapping"),
        (_bands(["unknown"]), "Sentinel-2 wavelength"),
        (_bands(["red"], sensor="aerial"), "wavelength"),
        (_bands(["b02", "blue"]), "Duplicate RAMEN channel"),
    ],
)
def test_unsupported_bands_raise_compatibility_error(bands: list[BandSpec], message: str) -> None:
    with pytest.raises(BandCompatibilityError, match=message):
        _model(bands)


def test_gsd_grid_bounds_and_resized_ground_extent() -> None:
    bands = _bands(["b02", "b03"]) + _bands(["vv"], sensor="s1", unit="db")
    with pytest.raises(ValueError, match="positive"):
        _model(bands, input_gsd=0.0)
    with pytest.raises(ValueError, match="square"):
        _model(bands)(torch.randn(1, 3, 64, 32))
    for target_gsd in (1000.0, 1.0):
        with pytest.raises(ValueError, match="adjust target_gsd"):
            _model(bands, target_gsd=target_gsd)(torch.randn(1, 3, 64, 64))

    # Non-exact ratio (64 px * 10 / 30 -> 21) exercises the scale_factor interpolation path.
    model = _model(bands, target_gsd=30.0)
    assert model.grid_side(64) == 21
    with torch.no_grad():
        assert model(torch.randn(1, 3, 64, 64)).shape == (1, 2 * TINY["embed_dim"])

    config = RunConfig.model_validate(
        {
            "model": {"name": "ramen_base", "kwargs": {"pretrained": False}},
            "datasets": ["m-eurosat"],
            "input": {"bands": "all", "image_size": 224},
        }
    )
    _, preset = resolve_run_config(config, "m-eurosat")
    s2 = get_bench_dataset_class("m-eurosat").resolve_band_specs("all")
    resized = build_model(preset, bands=s2, normalization="identity", resized_from=(64, 64)).eval()
    assert resized.grid_side(224) == 16


@pytest.mark.parametrize(
    ("dataset", "bands_sel", "native_side", "expected_input_gsd"),
    [
        ("resisc45", "rgb", 256, 1.0),
        ("flair2", "rgb", 512, 0.2),
        ("open_cities", "rgb", 512, 0.05),
        ("spacenet2", "all", 650, 0.3),
        ("spacenet7", "rgb", 512, 3.0),
    ],
)
def test_non_10m_dataset_overrides_fit_token_budget(
    dataset: str, bands_sel: str, native_side: int, expected_input_gsd: float
) -> None:
    preset = load_model_preset(ModelConfig(name="ramen_base", kwargs={"pretrained": False}))
    ds_preset = preset.for_dataset(dataset)
    bands = get_bench_dataset_class(dataset).resolve_band_specs(bands_sel)
    model = build_model(ds_preset, bands=bands, normalization="identity")
    assert model.input_gsd == pytest.approx(expected_input_gsd)
    assert model.grid_side(native_side) == 32


def test_preset_flops_segmentation_and_lora_gradients() -> None:
    flops_cfg, flops_preset = FlopsConfig(model=ModelConfig(name="ramen_base")).resolve()
    assert flops_cfg.input.band_source == "cloudsen12"
    assert flops_preset.kwargs == {"input_gsd": 10.0, "target_gsd": 160.0}
    released_layers = {f"blocks.{i}" for i in range(RELEASED["depth"])} | {"norm"}
    assert set(flops_preset.segmentation.layers) <= released_layers

    # Three-modality PASTIS-like input must survive SegmentationProbe's dry run and train LoRA.
    bands = (
        _bands(["b02", "b03"])
        + _bands(["vv_asc"], sensor="s1_asc", unit="db")
        + _bands(["vh_desc"], sensor="s1_desc", unit="db")
    )
    preset = load_model_preset(ModelConfig(name="ramen_base", kwargs={"pretrained": False}))
    model = build_model(preset, bands=bands, normalization="identity")
    assert preset.segmentation.lora_target_modules is not None
    assert len(apply_lora(model, preset.segmentation.lora_target_modules, rank=2, alpha=4.0)) == 8

    probe = SegmentationProbe(
        model, ["norm", "blocks.0"], num_classes=3, freeze_backbone=False, head_type="fpn"
    )
    assert probe.channels_list == [3 * TINY["embed_dim"]] * 2
    logits = probe(torch.randn(2, 4, 32, 32))
    assert logits.shape == (2, 3, 32, 32)
    logits.sum().backward()
    assert all(
        p.grad is not None and p.grad.any() for n, p in model.named_parameters() if "lora_B" in n
    )
    assert all(
        not p.requires_grad and p.grad is None
        for n, p in model.named_parameters()
        if "lora_" not in n
    )


def test_checkpoint_loads_strictly_after_sha256_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _model(_bands(["b02"]))
    state = {
        **source.state_dict(),
        "ltae.unused": torch.zeros(1),
        "dem_projector.dsm": torch.zeros(1),
    }
    path = tmp_path / "ramen_base_99.ckpt"
    torch.save({"state_dict": state}, path)

    monkeypatch.setattr(
        ramen, "load_checksums", lambda _: {"ramen_base_99.ckpt": sha256_file(path)}
    )
    loaded = RamenBench(_bands(["b02"]), checkpoint_path=path)
    assert all(torch.equal(loaded.state_dict()[k], v) for k, v in source.state_dict().items())

    monkeypatch.setattr(ramen, "load_checksums", lambda _: {"ramen_base_99.ckpt": "0" * 64})
    with pytest.raises(ValueError, match="SHA-256"):
        RamenBench(_bands(["b02"]), checkpoint_path=path)


@pytest.mark.slow
def test_released_weights_match_upstream(monkeypatch: pytest.MonkeyPatch) -> None:
    """Upstream ``RAMEN_Encoder`` at ca52286 on the same input (block 11, pooled)."""
    for key, value in RELEASED.items():
        monkeypatch.setitem(ramen._ARCH, key, value)
    bands = _bands(["blue", "green", "red", "nir"]) + _bands(["vv", "vh"], sensor="s1", unit="db")
    model = RamenBench(bands, input_gsd=10.0, normalization="identity").eval()
    images = torch.randn(2, 6, 64, 64, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        out = model(images)
    expected = torch.tensor(
        [
            [-0.0012, -0.0290, 0.1013, -0.0154, 0.0742, -0.0057],
            [0.0005, -0.0275, 0.0933, -0.0226, 0.0681, -0.0059],
        ]
    )
    expected_sar = torch.tensor(
        [
            [-0.0970, -0.0363, 0.0222, 0.0004, 0.0568, 0.0368],
            [-0.0957, -0.0337, 0.0202, -0.0147, 0.0542, 0.0337],
        ]
    )
    assert out.shape == (2, 2 * 768)
    assert torch.allclose(out[:, :6], expected, atol=1e-3)
    assert torch.allclose(out[:, 768:774], expected_sar, atol=1e-3)
