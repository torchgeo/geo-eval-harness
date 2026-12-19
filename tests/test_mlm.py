"""Regression tests for source-backed MLM definitions and dataset bindings."""

from dataclasses import replace
from datetime import UTC, datetime
from importlib import import_module

import pytest
import torch
from pydantic import ValidationError

from geo_eval_harness.config.catalog import list_model_configs
from geo_eval_harness.config.presets import (
    NORMALIZATIONS,
    ModelMLM,
    build_model,
    resolve_run_config,
)
from geo_eval_harness.config.run import RunConfig
from geo_eval_harness.config.schema import InputConfig, ModelConfig
from geo_eval_harness.datasets import get_bench_dataset_class
from geo_eval_harness.errors import UnsupportedNormalizationError
from geo_eval_harness.models._thor_encoder import _pinv_resize_matrix

pytest.importorskip("stac_model")

from stac_model.schema import MLModelProperties

from geo_eval_harness.mlm import _NON_HYPERPARAMETER_KWARGS, list_mlm_models, model_to_stac

_MODEL_CASES = {
    "rcf": ("eurosat", "rgb", 512),
    "clip/remoteclip_rn50": ("eurosat", "rgb", 2048),
    "timm/resnet50": ("eurosat", "rgb", 2048),
    "torchgeo/resnet18_s2rgb_moco": ("eurosat", "rgb", 512),
    "torchgeo/resnet50_s1_all_decur": ("eurosat-sar", "all", 2048),
    "torchgeo/dofa_base": ("eurosat", "all", 768),
    "torchgeo/panopticon": ("eurosat-sar", "all", 768),
    "ramen_base": ("eurosat", "all", 768),
    "terratorch/terramind_v1_base": ("eurosat", "all", 768),
    "terratorch/terramind_v1_base_rgb": ("eurosat", "rgb", 768),
    "terratorch/terramind_v1_base_s1": ("eurosat-sar", "all", 768),
}

_DATASET_PROBES = (
    ("eurosat", "rgb"),
    ("eurosat", "all"),
    ("eurosat-sar", "all"),
    ("ucmerced", "rgb"),
    ("m-forestnet", "all"),
)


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
    assert "/" not in item.id
    assert properties.input[0].bands == [f"{b.sensor}:{b.name}" for b in selected]
    assert [b["name"] for b in item.properties["bands"]] == list(properties.input[0].bands)
    expected_size = -1 if name == "ramen_base" else 224
    assert properties.input[0].input.shape == [-1, len(selected), expected_size, expected_size]
    assert properties.output[0].result.shape == [-1, output_size]
    assert item.properties["mlm:input"][0]["description"]
    assert item.properties["mlm:output"][0]["description"]
    assert not item.assets["model"].href.endswith("/models/__init__.py")
    if name == "clip/remoteclip_rn50":
        assert properties.name == "clip-remoteclip_rn50"
        assert item.assets["model"].href.endswith("/models/clip_vision.py")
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


def test_all_packaged_presets_resolve_to_valid_stac_items():
    """Tests that every catalog preset has MLM metadata and resolves cleanly."""
    catalog = list_model_configs()
    assert list_mlm_models() == catalog
    for name in catalog:
        item = None
        for dataset, bands in _DATASET_PROBES:
            config = RunConfig(
                model=ModelConfig(name=name),
                datasets=[dataset],
                input=InputConfig(bands=bands, image_size=None),
            )
            try:
                item = model_to_stac(config, dataset)
                break
            except ValueError:  # allow-except: probe compatible dataset/band pairs across presets
                continue
        assert item is not None, f"No compatible probe dataset found for {name!r}"
        assert "/" not in item.id
        properties = MLModelProperties.model_validate(item.properties)
        assert properties.output[0].result.shape[1] > 0
        hyperparameters = item.properties.get("mlm:hyperparameters") or {}
        assert not (set(hyperparameters) & _NON_HYPERPARAMETER_KWARGS), (
            f"{name} leaked non-hyperparameter kwargs: {set(hyperparameters) & _NON_HYPERPARAMETER_KWARGS}"
        )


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
    assert item.properties["sci:doi"] == "10.1038/s41467-021-24638-z"
    assert item.properties["sci:citation"] == "https://doi.org/10.1038/s41467-021-24638-z"
    assert any(
        link.rel == "cite-as" and link.href == "https://doi.org/10.1038/s41467-021-24638-z"
        for link in item.links
    )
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
        ("smarties/base", ".normalize_inputs"),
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


def test_thor_meta_build_does_not_poison_pinv_cache():
    """Tests that meta-device THOR inference keeps the cached resize matrix on CPU."""
    _pinv_resize_matrix.cache_clear()
    config = RunConfig(
        model=ModelConfig(name="thor/tiny"),
        datasets=["eurosat"],
        input=InputConfig(bands="all", image_size=None),
    )
    _, preset = resolve_run_config(config, "eurosat")
    bands = get_bench_dataset_class("eurosat").resolve_band_specs("all")
    preset = preset.model_copy(update={"kwargs": {**preset.kwargs, "pretrained": False}})
    with torch.device("meta"):
        meta_model = build_model(preset, bands=bands).eval()
        meta_out = meta_model(torch.empty(1, len(bands), 16, 16))
    assert meta_out.device.type == "meta"
    cpu_model = build_model(preset, bands=bands).eval()
    with torch.inference_mode():
        cpu_out = cpu_model(torch.zeros(1, len(bands), 16, 16))
    assert cpu_out.device.type == "cpu"
    assert cpu_out.shape == (1, 384)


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


def test_cirrus_zero_padding_recorded_in_torchgeo_conditioning():
    """Tests that absent B10 cirrus sets pad_cirrus in geo-eval:conditioning."""
    config = RunConfig(
        model=ModelConfig(name="torchgeo/resnet50_s2_all_moco"),
        datasets=["benv2"],
        input=InputConfig(bands="all"),
    )
    item = model_to_stac(config, "benv2")
    conditioning = item.properties["geo-eval:conditioning"]
    assert conditioning["pad_cirrus"] is True
    assert (
        len(get_bench_dataset_class("benv2").resolve_band_specs("all"))
        in conditioning["source_indices"]
    )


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


def test_dofa_and_panopticon_conditioning_avoid_fake_eo_wavelengths():
    """Tests that DOFA and Panopticon SAR conditioning do not invent EO wavelengths."""
    wrappers = import_module("geo_eval_harness.models.torchgeo_models")
    bands = get_bench_dataset_class("eurosat-sar").bands

    dofa = model_to_stac(
        RunConfig(
            model=ModelConfig(name="torchgeo/dofa_base"),
            datasets=["eurosat-sar"],
            input=InputConfig(bands="all"),
        ),
        "eurosat-sar",
    )
    assert dofa.properties["geo-eval:conditioning"]["wavelengths_um"] == (
        wrappers._resolve_dofa_wavelengths(bands, None)
    )
    assert all("eo:center_wavelength" not in b for b in dofa.properties["bands"])

    panopticon = model_to_stac(
        RunConfig(
            model=ModelConfig(name="torchgeo/panopticon"),
            datasets=["eurosat-sar"],
            input=InputConfig(bands="all"),
        ),
        "eurosat-sar",
    )
    assert panopticon.properties["geo-eval:conditioning"]["chn_ids"] == (
        wrappers._resolve_panopticon_chn_ids(bands)
    )
    assert all("eo:center_wavelength" not in b for b in panopticon.properties["bands"])


def test_ramen_bimodal_output_and_dataset_overrides_update_identity():
    """Tests multimodal RAMEN width and dataset overrides altering THOR/SMARTIES metadata."""
    ramen = model_to_stac(
        RunConfig(
            model=ModelConfig(name="ramen_base"), datasets=["benv2"], input=InputConfig(bands="all")
        ),
        "benv2",
    )
    assert ramen.properties["mlm:output"][0]["result"]["shape"] == [-1, 1536]

    thor_eurosat = model_to_stac(
        RunConfig(
            model=ModelConfig(name="thor/tiny"),
            datasets=["eurosat"],
            input=InputConfig(bands="all"),
        ),
        "eurosat",
    )
    thor_burn = model_to_stac(
        RunConfig(
            model=ModelConfig(name="thor/tiny"),
            datasets=["burn_scars"],
            input=InputConfig(bands="all"),
        ),
        "burn_scars",
    )
    assert thor_burn.id != thor_eurosat.id
    assert thor_burn.properties["mlm:hyperparameters"]["patch_size"] == 32
    assert thor_burn.properties["mlm:hyperparameters"]["input_gsd"] == 30.0

    smarties_dyn = model_to_stac(
        RunConfig(
            model=ModelConfig(name="smarties/base"),
            datasets=["dynamic_earthnet"],
            input=InputConfig(bands="rgb"),
        ),
        "dynamic_earthnet",
    )
    assert "value_scaling" in smarties_dyn.properties["mlm:input"][0]


def test_normalization_and_spatial_settings_variants(monkeypatch):
    """Tests minmax, minmax_zscore, identity, constant-band fallback, and unresized shapes."""
    minmax = model_to_stac(
        RunConfig(
            model=ModelConfig(name="timm/resnet50"),
            datasets=["eurosat"],
            input=InputConfig(normalization="minmax", interpolation="bicubic"),
        ),
        "eurosat",
    )
    assert minmax.properties["mlm:input"][0]["value_scaling"][0]["type"] == "min-max"
    assert minmax.properties["mlm:input"][0]["resize_type"] == "interpolation-cubic"

    mm_zscore = model_to_stac(
        RunConfig(
            model=ModelConfig(name="timm/resnet50"),
            datasets=["eurosat"],
            input=InputConfig(normalization="minmax_zscore"),
        ),
        "eurosat",
    )
    assert mm_zscore.properties["mlm:input"][0]["pre_processing_function"]["expression"].endswith(
        ".normalize_inputs"
    )

    identity = model_to_stac(
        RunConfig(
            model=ModelConfig(name="timm/resnet50"),
            datasets=["eurosat"],
            input=InputConfig(normalization="none", image_size=None),
        ),
        "eurosat",
    )
    assert "value_scaling" not in identity.properties["mlm:input"][0]
    assert identity.properties["mlm:input"][0]["pre_processing_function"] is None
    assert "resize_type" not in identity.properties["mlm:input"][0]
    assert identity.properties["mlm:input"][0]["input"]["shape"] == [-1, 3, -1, -1]

    bench = get_bench_dataset_class("eurosat")
    flat_bands = [replace(b, min=1.0, max=1.0) for b in bench.resolve_band_specs("rgb")]
    monkeypatch.setattr(bench, "resolve_band_specs", lambda _bands: flat_bands)
    fallback = model_to_stac(
        RunConfig(
            model=ModelConfig(name="timm/resnet50"),
            datasets=["eurosat"],
            input=InputConfig(normalization="minmax"),
        ),
        "eurosat",
    )
    assert fallback.properties["mlm:input"][0]["pre_processing_function"]["expression"].endswith(
        ".normalize_inputs"
    )


def test_weights_url_fallback_for_torchgeo_checkpoint(monkeypatch):
    """Tests TorchGeo weights enum URL fallback when preset.mlm.weights_url is unset."""
    orig = import_module("geo_eval_harness.mlm").load_model_preset

    def without_url(selection, **kwargs):
        preset = orig(selection, **kwargs)
        if preset.mlm is not None:
            return preset.model_copy(
                update={"mlm": preset.mlm.model_copy(update={"weights_url": None})}
            )
        return preset

    monkeypatch.setattr("geo_eval_harness.mlm.load_model_preset", without_url)
    monkeypatch.setattr("geo_eval_harness.config.presets.load_model_preset", without_url)
    item = model_to_stac(
        RunConfig(model=ModelConfig(name="torchgeo/resnet18_s2rgb_moco"), datasets=["eurosat"]),
        "eurosat",
    )
    assert item.assets["weights"].roles == ["mlm:model", "mlm:weights"]
    assert item.assets["weights"].extra_fields["mlm:artifact_type"] == "torch.save"


@pytest.mark.parametrize(
    ["model", "settings", "message"],  # noqa: PT006
    [
        (ModelConfig(name="rcf", kwargs={"features": 16}), InputConfig(), "constructor overrides"),
        (ModelConfig(name="rcf"), InputConfig(time_steps=2), "not time series"),
        (ModelConfig(name="rcf"), InputConfig(normalization="model"), "does not support"),
        (ModelConfig(name="eosfm"), InputConfig(normalization="model"), "does not support"),
        (
            ModelConfig(name="tessera_v2/medium"),
            InputConfig(normalization="dataset"),
            "requires --normalization model",
        ),
        (ModelConfig(name="anysat_base"), InputConfig(), "refuses 'treesatai'"),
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
    dataset = "treesatai" if model.name == "anysat_base" else "eurosat"
    config = RunConfig(model=model, datasets=[dataset], input=settings)
    with pytest.raises((ValueError, UnsupportedNormalizationError), match=message):
        model_to_stac(config, dataset)


def test_mlm_schema_and_input_validation_errors(monkeypatch):
    """Tests ModelMLM schema guards and duplicate-band/unannotated-preset rejections."""
    with pytest.raises(ValidationError, match="output_size is required"):
        ModelMLM(architecture="ViT", description="Missing output_size", pretrained=False)
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ModelMLM(
            architecture="ViT",
            description="Unknown key",
            output_size=768,
            pretrained=False,
            typo_key=True,
        )

    bench = get_bench_dataset_class("eurosat")
    dup_bands = [bench.resolve_band_specs("rgb")[0]] * 2
    monkeypatch.setattr(bench, "resolve_band_specs", lambda _bands: dup_bands)
    with pytest.raises(ValueError, match="distinct sensor/name pairs"):
        model_to_stac(RunConfig(model=ModelConfig(name="rcf"), datasets=["eurosat"]), "eurosat")

    orig_resolve = import_module("geo_eval_harness.mlm").resolve_run_config

    def unannotated(cfg, ds):
        eff, preset = orig_resolve(cfg, ds)
        return eff, preset.model_copy(update={"mlm": None})

    monkeypatch.setattr("geo_eval_harness.mlm.resolve_run_config", unannotated)
    with pytest.raises(ValueError, match="no reviewed MLM annotations"):
        model_to_stac(RunConfig(model=ModelConfig(name="rcf"), datasets=["eurosat"]), "eurosat")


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
