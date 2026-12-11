"""Regression tests for source-backed MLM definitions and dataset bindings."""

from datetime import UTC, datetime
from importlib import import_module

import pytest
import torch
import yaml

from geo_eval_harness.config.presets import build_model, resolve_run_config
from geo_eval_harness.config.run import RunConfig
from geo_eval_harness.config.schema import InputConfig, ModelConfig
from geo_eval_harness.datasets import get_bench_dataset_class

pytest.importorskip("stac_model")

from geo_eval_harness.mlm import (
    GeoEvalMLModelProperties,
    export_model_to_pt2,
    list_mlm_models,
    model_to_stac,
)

_MODEL_CASES = {
    "rcf": ("eurosat", "rgb", 512),
    "imagestats": ("eurosat", "rgb", 12),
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
    monkeypatch.setattr("geo_eval_harness.config.presets.model_constructor", unexpected_build)
    bench = get_bench_dataset_class(dataset)
    monkeypatch.setattr(bench, "get_dataset", unexpected_build)
    config = RunConfig(
        model=ModelConfig(name=name), datasets=[dataset], input=InputConfig(bands=bands)
    )
    assert name in list_mlm_models()
    item = model_to_stac(config, dataset)
    properties = GeoEvalMLModelProperties.model_validate(item.properties)
    selected = bench.resolve_band_specs(bands)
    assert properties.input[0].bands == [f"{b.sensor}:{b.name}" for b in selected]
    assert [b["name"] for b in item.properties["bands"]] == list(properties.input[0].bands)
    assert properties.input[0].input.shape == [-1, len(selected), 224, 224]
    assert properties.output[0].result.shape == [-1, output_size]
    assert properties.tasks == {"similarity-search"}
    assert properties.output[0].tasks == {"similarity-search"}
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
    if name == "imagestats":
        assert properties.input[0].value_scaling is None
        assert properties.input[0].pre_processing_function is None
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
    metadata = GeoEvalMLModelProperties.model_validate(item.properties)
    assert metadata.hyperparameters == {
        "features": 512,
        "kernel_size": 3,
        "mode": "gaussian",
        "seed": 0,
        "stats_mode": "mean",
    }
    assert metadata.input[0].resize_type == "interpolation-linear"


def test_pt2_export_preserves_model_properties_and_inference(tmp_path):
    """Tests the generic exporter with a small module matching RCF's input/output contract."""
    from torch.export.pt2_archive._package import load_pt2

    config = RunConfig(
        model=ModelConfig(name="rcf"),
        datasets=["eurosat"],
        input=InputConfig(bands="rgb", image_size=8),
    )
    item = model_to_stac(config, "eurosat")
    model = torch.nn.Sequential(
        torch.nn.AdaptiveAvgPool2d((1, 1)),
        torch.nn.Flatten(),
        torch.nn.Linear(3, 512),
    ).eval()
    archive_path = tmp_path / "encoder.pt2"
    asset = export_model_to_pt2(item, model, archive_path)
    archive = load_pt2(archive_path)
    inputs = torch.rand(2, 3, 8, 8, generator=torch.Generator().manual_seed(7))
    with torch.inference_mode():
        expected = model(inputs)
        actual = archive.exported_programs["model"].module()(inputs)
    torch.testing.assert_close(actual, expected)
    assert asset.href == archive_path.resolve().as_uri()
    assert item.properties["mlm:hyperparameters"]["seed"] == 0
    assert "mlm:accelerator" not in item.properties
    metadata = yaml.safe_load(archive.extra_files["mlm-metadata"])["properties"]
    assert metadata["hyperparameters"]["seed"] == 0


def test_model_native_preprocessing_comes_from_preset_without_importing_model(monkeypatch):
    """Tests the preset's native preprocessing metadata without importing its implementation."""

    def unexpected_import(*args, **kwargs):
        pytest.fail("MLM resolution must use source-backed annotations, not import model code.")

    monkeypatch.setattr("geo_eval_harness.config.presets.model_constructor", unexpected_import)
    config = RunConfig(
        model=ModelConfig(name="olmoearth_base"),
        datasets=["eurosat"],
        input=InputConfig(bands="rgb"),
    )
    item = model_to_stac(config, "eurosat")
    metadata = GeoEvalMLModelProperties.model_validate(item.properties)
    assert metadata.input[0].input.shape == [-1, 3, -1, -1]
    assert (
        metadata.input[0].pre_processing_function.expression
        == "geo_eval_harness.models.OlmoEarthBenchModel.normalize_sensor_group"
    )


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
    metadata = GeoEvalMLModelProperties.model_validate(item.properties)
    assert metadata.hyperparameters["clip_sigma"] == 2.0
    assert "weights_member" not in metadata.hyperparameters


def test_terramind_input_and_model_parameters_use_mlm_fields():
    """Tests modality-specific inputs and encoder settings are represented by MLM."""
    config = RunConfig(
        model=ModelConfig(name="terratorch/terramind_v1_base"),
        datasets=["eurosat"],
    )
    item = model_to_stac(config, "eurosat")
    metadata = GeoEvalMLModelProperties.model_validate(item.properties)
    assert metadata.input[0].name == "S2L2A imagery"
    assert metadata.hyperparameters is None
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
    assert changed.id != first.id
    assert changed.properties["mlm:input"][0]["input"]["shape"] == [-1, 13, 224, 224]
    assert changed.assets["preset"].href == (
        "https://raw.githubusercontent.com/crim-ca/geo-eval-harness/revision"
        "/src/geo_eval_harness/conf/model/rcf.yaml"
    )
