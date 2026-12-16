"""Regression tests for source-backed MLM definitions and dataset bindings."""

from datetime import UTC, datetime
from importlib import import_module

import pytest
import torch

from geo_eval_harness.config.presets import NORMALIZATIONS, build_model, resolve_run_config
from geo_eval_harness.config.run import RunConfig
from geo_eval_harness.config.schema import InputConfig, ModelConfig
from geo_eval_harness.datasets import get_bench_dataset_class

pytest.importorskip("stac_model")

from stac_model.schema import MLModelProperties

from geo_eval_harness.mlm import list_mlm_models, model_to_stac

_MODEL_CASES = {
    "rcf": ("eurosat", "rgb", 512),
    "clip/remoteclip_rn50": ("eurosat", "rgb", 2048),
    "timm/resnet50": ("eurosat", "rgb", 2048),
    "torchgeo/resnet18_s2rgb_moco": ("eurosat", "rgb", 512),
    "torchgeo/resnet50_s1_all_decur": ("eurosat-sar", "all", 2048),
    "torchgeo/dofa_base": ("eurosat", "all", 768),
    "terratorch/terramind_v1_base": ("eurosat", "all", 768),
    "terratorch/terramind_v1_base_rgb": ("eurosat", "rgb", 768),
    "terratorch/terramind_v1_base_s1": ("eurosat-sar", "all", 768),
}


@pytest.mark.parametrize(
    ["name", "dataset", "bands", "output_size"],  # noqa: PT006
    [(name, *case) for name, case in _MODEL_CASES.items()],
)
def test_definitions_bind_dataset_metadata_without_building_models(
    name, dataset, bands, output_size, monkeypatch
):
    """Tests schema resolution and band cross-references without runtime construction."""

    def unexpected_build(*args, **kwargs):
        pytest.fail("Metadata resolution must not construct a model or read samples.")

    monkeypatch.setattr("geo_eval_harness.config.presets.build_model", unexpected_build)
    bench = get_bench_dataset_class(dataset)
    monkeypatch.setattr(bench, "get_dataset", unexpected_build)
    config = RunConfig(
        model=ModelConfig(name=name), datasets=[dataset], input=InputConfig(bands=bands)
    )
    assert name in list_mlm_models()
    item = model_to_stac(config, dataset)
    properties = MLModelProperties.model_validate(item.properties)
    selected = bench.resolve_band_specs(bands)
    assert properties.input[0].bands == [f"{b.sensor}:{b.name}" for b in selected]
    assert [b["name"] for b in item.properties["bands"]] == list(properties.input[0].bands)
    assert properties.input[0].input.shape == [-1, len(selected), 224, 224]
    assert properties.output[0].result.shape == [-1, output_size]
    if name == "clip/remoteclip_rn50":
        assert properties.name == "clip-remoteclip_rn50"
    assert properties.tasks == set()
    assert properties.output[0].tasks == set()
    assert "embedding" in item.properties["keywords"]
    assert "geo-eval:dataset" not in item.properties
    assert "classification:classes" not in item.properties
    assert "label:classes" not in item.properties
    assert any(
        link.rel == "related"
        and link.title == f"Evaluation dataset definition: {dataset} (not pretraining provenance)"
        for link in item.links
    )
    assert "geo-eval:configuration" not in item.properties
    assert "mlm:total_parameters" not in item.properties
    assert "mlm:framework_version" not in item.properties
    if "torchgeo/" in name:
        assert "/resolve/" in item.assets["weights"].href
        assert item.assets["weights"].roles == ["mlm:model", "mlm:weights"]


def test_rcf_metadata_matches_real_normalization_and_feature_shape():
    """Tests that inferred RCF dimensions and per-band scaling agree with actual inference."""
    config = RunConfig(
        model=ModelConfig(name="rcf"),
        datasets=["eurosat"],
        input=InputConfig(bands=["blue", "red"], image_size=16),
    )
    item = model_to_stac(config, "eurosat")
    effective, preset = resolve_run_config(config, "eurosat")
    bands = get_bench_dataset_class("eurosat").resolve_band_specs(effective.input.bands)
    model = build_model(preset, bands=bands, normalization="bandspec_zscore").eval()
    values = torch.rand(2, 2, 16, 16, generator=torch.Generator().manual_seed(3))
    scaling = item.properties["mlm:input"][0]["value_scaling"]
    normalized = torch.stack(
        [(values[:, i] - s["mean"]) / s["stddev"] for i, s in enumerate(scaling)], dim=1
    )
    torch.testing.assert_close(model.normalize_inputs(values), normalized)
    with torch.inference_mode():
        features = model(values)
    assert features.shape == (2, item.properties["mlm:output"][0]["result"]["shape"][1])
    assert item.properties["mlm:pretrained_source"] is None
    metadata = MLModelProperties.model_validate(item.properties)
    assert item.properties["mlm:hyperparameters"] == {
        "features": 512,
        "kernel_size": 3,
        "mode": "gaussian",
        "seed": 0,
        "stats_mode": "mean",
    }
    assert metadata.input[0].resize_type == "interpolation-linear"


@pytest.mark.parametrize(
    ["name", "selection"],  # noqa: PT006
    [("imagestats", "rgb"), ("handcrafted_level3", "all")],
)
def test_band_dependent_definitions_match_baseline_inference(name, selection):
    """Tests resolved widths and fixed identity normalization against real baseline inference."""
    config = RunConfig(
        model=ModelConfig(name=name),
        datasets=["eurosat"],
        input=InputConfig(bands=selection, image_size=16),
    )
    item = model_to_stac(config, "eurosat")
    effective, preset = resolve_run_config(config, "eurosat")
    bands = get_bench_dataset_class("eurosat").resolve_band_specs(effective.input.bands)
    model = build_model(
        preset, bands=bands, normalization=NORMALIZATIONS[effective.input.normalization]
    ).eval()
    values = torch.rand(2, len(bands), 16, 16, generator=torch.Generator().manual_seed(7))
    torch.testing.assert_close(model.normalize_inputs(values), values)
    assert "value_scaling" not in item.properties["mlm:input"][0]
    with torch.inference_mode():
        features = model(values)
    assert features.shape == (2, item.properties["mlm:output"][0]["result"]["shape"][1])


@pytest.mark.parametrize(
    ["name", "expression"],  # noqa: PT006
    [
        ("olmoearth_v1_3_base_student128", ".normalize_sensor_group"),
        ("smarties/base", "._normalizer"),
    ],
)
def test_internal_normalization_is_not_described_as_dataset_zscores(name, expression):
    """Tests internally normalized encoders reference their actual processing stage."""
    config = RunConfig(model=ModelConfig(name=name), datasets=["eurosat"])
    item = model_to_stac(config, "eurosat")
    model_input = item.properties["mlm:input"][0]
    assert "value_scaling" not in model_input
    assert model_input["pre_processing_function"]["expression"].endswith(expression)
    if name.startswith("olmoearth"):
        assert item.properties["mlm:output"][0]["result"]["shape"] == [-1, 128]


@pytest.mark.parametrize(
    ["name", "selection", "size"],  # noqa: PT006
    [
        ("timm/vgg16", "rgb", 224),
        ("timm/mobilenetv3_small_100", "rgb", 224),
        ("thor/tiny", "all", None),
    ],
)
def test_readout_dimensions_match_weightless_wrapper_inference(name, selection, size):
    """Tests pooled readouts and grouped concatenation against actual meta-device inference."""
    config = RunConfig(
        model=ModelConfig(name=name),
        datasets=["eurosat"],
        input=InputConfig(bands=selection, image_size=size),
    )
    item = model_to_stac(config, "eurosat")
    _, preset = resolve_run_config(config, "eurosat")
    bands = get_bench_dataset_class("eurosat").resolve_band_specs(selection)
    preset = preset.model_copy(update={"kwargs": {**preset.kwargs, "pretrained": False}})
    with torch.device("meta"):
        model = build_model(preset, bands=bands).eval()
        features = model(torch.empty(1, len(bands), size or 16, size or 16))
    assert features.shape == (1, item.properties["mlm:output"][0]["result"]["shape"][1])


def test_sar_conditioning_retains_units_and_checkpoint_order():
    """Tests that SAR metadata never invents optical bands and preserves channel permutation."""
    config = RunConfig(
        model=ModelConfig(name="torchgeo/resnet50_s1_all_decur"),
        datasets=["eurosat-sar"],
        input=InputConfig(bands=["vh", "vv"], normalization="model"),
    )
    item = model_to_stac(config, "eurosat-sar")
    assert item.properties["geo-eval:conditioning"]["source_indices"] == [1, 0]
    assert [b["unit"] for b in item.properties["bands"]] == ["db", "db"]
    assert all("eo:center_wavelength" not in b for b in item.properties["bands"])
    assert all("/eo/" not in uri for uri in item.stac_extensions)
    model_input = item.properties["mlm:input"][0]
    assert "value_scaling" not in model_input
    assert model_input["pre_processing_function"]["expression"].endswith(".normalize_inputs")
    assert item.properties["mlm:hyperparameters"]["clip_sigma"] == 2.0
    assert "weights_member" not in item.properties["mlm:hyperparameters"]


def test_terramind_input_and_model_parameters_use_mlm_fields():
    """Tests modality-specific inputs and encoder settings are represented by MLM."""
    config = RunConfig(
        model=ModelConfig(name="terratorch/terramind_v1_base"),
        datasets=["eurosat"],
    )
    item = model_to_stac(config, "eurosat")
    metadata = MLModelProperties.model_validate(item.properties)
    assert metadata.input[0].name == "S2L2A imagery"
    assert item.properties["mlm:hyperparameters"] == {"modality": "S2L2A"}
    assert "geo-eval:configuration" not in item.properties


def test_dofa_conditioning_uses_wrapper_wavelengths_without_faking_sensor_metadata():
    """Tests that DOFA's SAR conditioning placeholder is not published as an EO wavelength."""
    config = RunConfig(
        model=ModelConfig(name="torchgeo/dofa_base"),
        datasets=["eurosat-sar"],
        input=InputConfig(bands="all"),
    )
    item = model_to_stac(config, "eurosat-sar")
    wrappers = import_module("geo_eval_harness.models.torchgeo_models")
    bands = get_bench_dataset_class("eurosat-sar").bands
    assert item.properties["geo-eval:conditioning"]["wavelengths_um"] == (
        wrappers._resolve_dofa_wavelengths(bands, None)
    )
    assert all("eo:center_wavelength" not in b for b in item.properties["bands"])


@pytest.mark.parametrize(
    ["model", "settings", "message"],  # noqa: PT006
    [
        (ModelConfig(name="rcf", kwargs={"features": 16}), InputConfig(), "constructor overrides"),
        (ModelConfig(name="rcf"), InputConfig(time_steps=2), "not time series"),
        (ModelConfig(name="rcf"), InputConfig(normalization="model"), "does not support"),
        (
            ModelConfig(name="torchgeo/resnet50_s1_all_decur"),
            InputConfig(),
            "requires Sentinel-1 bands",
        ),
    ],
)
def test_unsupported_definitions_fail_instead_of_emitting_misleading_items(
    model, settings, message
):
    """Tests that unsupported customizations and incompatible fixed-band inputs fail explicitly."""
    config = RunConfig(model=model, datasets=["eurosat"], input=settings)
    with pytest.raises(ValueError, match=message):
        model_to_stac(config, "eurosat")


def test_export_requires_selected_dataset_and_aware_creation_time():
    """Tests that catalog context cannot silently substitute another dataset or time zone."""
    config = RunConfig(model=ModelConfig(name="rcf"), datasets=["eurosat"])
    with pytest.raises(ValueError, match="not selected"):
        model_to_stac(config, "eurosat-sar")
    with pytest.raises(ValueError, match="time zone"):
        model_to_stac(config, "eurosat", created=datetime(2026, 12, 9))
    item = model_to_stac(config, "eurosat", created=datetime(2026, 12, 9, tzinfo=UTC))
    assert item.datetime == datetime(2026, 12, 9, tzinfo=UTC)
    assert item.geometry is None
    assert item.bbox is None


def test_catalog_identity_distinguishes_inputs_and_retains_source_revision():
    """Tests that differing model inputs coexist in a catalog without creation-time churn."""
    config = RunConfig(model=ModelConfig(name="rcf"), datasets=["eurosat"])
    first = model_to_stac(config, "eurosat", created=datetime(2026, 12, 8, tzinfo=UTC))
    repeated = model_to_stac(config, "eurosat", created=datetime(2026, 12, 9, tzinfo=UTC))
    changed = model_to_stac(
        config.model_copy(update={"input": InputConfig(bands="all")}),
        "eurosat",
        source_root="https://raw.githubusercontent.com/crim-ca/geo-eval-harness/revision/",
    )
    assert first.id == repeated.id
    reseeded = model_to_stac(
        config.model_copy(update={"runtime": config.runtime.model_copy(update={"seed": 3})}),
        "eurosat",
    )
    assert reseeded.id != first.id
    assert changed.id != first.id
    assert changed.properties["mlm:input"][0]["input"]["shape"] == [-1, 13, 224, 224]
    assert changed.assets["preset"].href == (
        "https://raw.githubusercontent.com/crim-ca/geo-eval-harness/revision"
        "/src/geo_eval_harness/conf/model/rcf.yaml"
    )
