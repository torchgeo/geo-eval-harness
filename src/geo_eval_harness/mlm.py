"""Resolve annotated model presets and dataset metadata into STAC MLM Items.

Install the ``mlm`` extra before importing this module. Resolution does not construct
models, read samples, or download checkpoints.
"""

from datetime import UTC, datetime
from hashlib import sha256
from importlib import import_module
from json import dumps
from pathlib import Path
from typing import Annotated, Any

import pystac
import torch
from stac_model.base import OmitIfNone
from stac_model.schema import MLModelExtension, MLModelProperties

from geo_eval_harness.bands import BandSpec
from geo_eval_harness.config.catalog import list_model_configs
from geo_eval_harness.config.presets import (
    NORMALIZATIONS,
    ModelPreset,
    load_model_preset,
    resolve_run_config,
)
from geo_eval_harness.config.run import RunConfig
from geo_eval_harness.config.schema import InputConfig, ModelConfig
from geo_eval_harness.datasets import get_bench_dataset_class

_REPOSITORY = "https://github.com/torchgeo/geo-eval-harness"
_RAW = "https://raw.githubusercontent.com/torchgeo/geo-eval-harness/main"
_EO_SCHEMA = "https://stac-extensions.github.io/eo/v2.0.0/schema.json"
_SCI_SCHEMA = "https://stac-extensions.github.io/scientific/v1.0.0/schema.json"
_INTERPOLATION_TYPES = {
    "area": "interpolation-area",
    "bilinear": "interpolation-linear",
    "bicubic": "interpolation-cubic",
    "nearest": "interpolation-nearest",
}
_NON_HYPERPARAMETER_KWARGS = {
    "auto_resize",
    "backbone_name",
    "factory",
    "model_name",
    "pretrained",
    "target_size",
    "weights_class",
    "weights_member",
}


class GeoEvalMLModelProperties(MLModelProperties):
    """STAC Machine Learning Model (MLM) properties with hyperparameters preserved.

    The supported ``stac-model`` release does not yet include ``mlm:hyperparameters`` in its
    Pydantic model. This subclass keeps that standard MLM field during validation and export.
    """

    hyperparameters: Annotated[dict[str, Any] | None, OmitIfNone] = None


def list_mlm_models() -> list[str]:
    """Return presets with reviewed MLM annotations."""
    return [
        name
        for name in list_model_configs()
        if load_model_preset(ModelConfig(name=name)).mlm is not None
    ]


def _band_metadata(band: BandSpec) -> dict[str, Any]:
    data: dict[str, Any] = {
        "name": f"{band.sensor}:{band.name}",
        "description": f"{band.sensor} band {band.name}, source key {band.source_name!r}.",
        "data_type": "float32",
        "statistics": {
            "mean": band.mean,
            "stddev": band.std,
            "minimum": band.min,
            "maximum": band.max,
        },
    }
    if band.unit is not None:
        data["unit"] = band.unit
    if band.wavelength_um is not None:
        data["eo:center_wavelength"] = band.wavelength_um
    return data


def _input_details(
    preset: ModelPreset, bands: list[BandSpec], settings: InputConfig
) -> dict[str, Any]:
    if preset.mlm is None:
        raise ValueError(f"{preset.name!r} has no reviewed MLM annotations.")
    if preset.mlm.input_adapter == "dofa":
        wrappers = import_module("geo_eval_harness.models.torchgeo_models")
        return {"wavelengths_um": wrappers._resolve_dofa_wavelengths(bands, None)}
    if preset.mlm.input_adapter == "terramind":
        wrappers = import_module("geo_eval_harness.models.terratorch_models")
        modality = preset.kwargs["modality"]
        preferred = ("s1", "sar") if modality in {"S1GRD", "S1RTC"} else ("s2",)
        indices, names = wrappers.select_src_bands(
            bands, list(wrappers.TERRAMIND_MODALITY_BANDS[modality]), preferred_sensors=preferred
        )
        return {"modality": modality, "source_indices": indices, "model_bands": names}
    if preset.mlm.input_adapter == "torchgeo-checkpoint":
        wrappers = import_module("geo_eval_harness.models.torchgeo_models")
        weights = wrappers._resolve_torchgeo_weights(
            preset.kwargs["weights_class"], preset.kwargs["weights_member"]
        )
        order = wrappers.checkpoint_band_order(weights.meta)
        if order:
            mapping = wrappers.CheckpointBands(
                bands,
                order,
                preset.kwargs["weights_member"],
                native=settings.normalization == "model",
            )
            return {"checkpoint_bands": list(order), "source_indices": mapping.indices}
    return {}


def _output_size(preset: ModelPreset, bands: list[BandSpec]) -> int:
    if preset.mlm is None:
        raise ValueError(f"{preset.name!r} has no reviewed MLM annotations.")
    adapter = preset.mlm.input_adapter
    if adapter == "image-stats":
        return 4 * len(bands)
    if adapter == "handcrafted":
        module = import_module("geo_eval_harness.models.handcrafted")
        maps, _ = module.build_maps(bands)
        level = preset.kwargs.get("level", 2)
        return len(maps) * sum(len(names) for names in module._LEVEL_NAMES[:level])
    if adapter == "thor":
        module = import_module("geo_eval_harness.models.thor")
        groups = module.route_bands(bands, preset.kwargs.get("ignore_bands", ()))
        width = module.THOR_VARIANTS[preset.kwargs["variant"]].embed_dim
        return width * (len(groups) if preset.kwargs.get("merge", "concat") == "concat" else 1)
    if adapter == "ramen":
        module = import_module("geo_eval_harness.models.ramen")
        return module._ARCH["embed_dim"] * len(module._route_bands(bands))
    return preset.mlm.output_size or -1


def _hyperparameters(preset: ModelPreset) -> dict[str, Any] | None:
    parameters = {
        key: value for key, value in preset.kwargs.items() if key not in _NON_HYPERPARAMETER_KWARGS
    }
    return parameters or None


def _model_input(
    preset: ModelPreset, settings: InputConfig, bands: list[BandSpec]
) -> dict[str, Any]:
    size = settings.image_size or -1
    data: dict[str, Any] = {
        "name": "images",
        "description": (
            "Raw dataset values after the run's spatial resize. Scaling describes operations "
            "embedded in the configured wrapper. Do not apply them again before calling "
            "forward_patch_features."
        ),
        "bands": [f"{b.sensor}:{b.name}" for b in bands],
        "input": {
            "shape": [-1, len(bands), size, size],
            "dim_order": ["batch", "bands", "height", "width"],
            "data_type": "float32",
        },
        "resize_type": (
            _INTERPOLATION_TYPES[settings.interpolation]
            if settings.image_size is not None
            else None
        ),
        "pre_processing_function": None,
    }
    if preset.mlm is not None and preset.mlm.input_adapter == "terramind":
        data["name"] = f"{preset.kwargs['modality']} imagery"
    policy = preset.mlm.fixed_normalization or NORMALIZATIONS[settings.normalization]
    preprocessing = preset.mlm.preprocessing if preset.mlm is not None else None
    if policy == "model_native" and preset.mlm is not None:
        preprocessing = preset.mlm.native_preprocessing or preprocessing
    if preprocessing is not None:
        data["pre_processing_function"] = {
            "format": "python",
            "expression": preprocessing,
            "description": "Per-sensor processing embedded in the configured wrapper.",
        }
    elif policy == "bandspec_zscore":
        data["value_scaling"] = [
            {"type": "z-score", "mean": b.mean, "stddev": max(b.std, 1e-8)} for b in bands
        ]
    elif policy == "minmax" and all(b.max - b.min >= 1e-8 for b in bands):
        data["value_scaling"] = [
            {"type": "min-max", "minimum": b.min, "maximum": b.max} for b in bands
        ]
    elif policy != "identity":
        data["pre_processing_function"] = {
            "format": "python",
            "expression": f"{preset.target}.normalize_inputs",
            "description": (
                "Bound method of the configured wrapper, already called by its public forward. "
                "Includes unit conversion, clipping, channel selection, and composed scaling "
                "where required. Not a standalone function."
            ),
        }
    return data


def _model_properties(
    preset: ModelPreset, settings: InputConfig, bands: list[BandSpec]
) -> GeoEvalMLModelProperties:
    if preset.mlm is None:
        raise ValueError(f"{preset.name!r} has no reviewed MLM annotations.")
    properties: dict[str, Any] = {
        "name": preset.name,
        "architecture": preset.mlm.architecture,
        "framework": "PyTorch",
        "tasks": ["similarity-search"],
        "pretrained": preset.mlm.pretrained,
        "pretrained_source": preset.mlm.pretrained_source,
        "input": [_model_input(preset, settings, bands)],
        "output": [
            {
                "name": "embeddings",
                "description": "Image-level embedding vector.",
                "tasks": ["similarity-search"],
                "bands": [],
                "result": {
                    "shape": [-1, _output_size(preset, bands)],
                    "dim_order": ["batch", "features"],
                    "data_type": "float32",
                },
            }
        ],
    }
    hyperparameters = _hyperparameters(preset)
    if hyperparameters is not None:
        properties["hyperparameters"] = hyperparameters
    return GeoEvalMLModelProperties.model_validate(properties)


def _add_assets(item: pystac.Item, selection: str, preset: ModelPreset, source_root: str) -> None:
    module, _, _ = preset.target.rpartition(".")
    source_path = module.replace(".", "/")
    if module == "geo_eval_harness.models":
        source_path += "/__init__"
    item.add_asset(
        "model",
        pystac.Asset(
            href=f"{source_root}/src/{source_path}.py",
            media_type="text/x-python",
            roles=["mlm:model", "mlm:source_code", "code"],
            extra_fields={
                "mlm:artifact_type": "python",
                "mlm:entrypoint": f"{preset.target}.forward_patch_features",
                "bands": [{"name": band["name"]} for band in item.properties["bands"]],
            },
        ),
    )
    item.add_asset(
        "preset",
        pystac.Asset(
            href=f"{source_root}/src/geo_eval_harness/conf/model/{selection}.yaml",
            media_type="application/yaml",
            roles=["metadata"],
        ),
    )
    if preset.mlm is not None and preset.mlm.weights_url is not None:
        item.add_asset(
            "weights",
            pystac.Asset(
                href=preset.mlm.weights_url,
                media_type="application/octet-stream",
                roles=["mlm:model", "mlm:weights"],
                extra_fields={"mlm:artifact_type": preset.mlm.weights_type},
            ),
        )
    elif "weights_class" in preset.kwargs:
        weights_class = getattr(import_module("torchgeo.models"), preset.kwargs["weights_class"])
        weights = weights_class[preset.kwargs["weights_member"]]
        item.add_asset(
            "weights",
            pystac.Asset(
                href=weights.url,
                media_type="application/octet-stream",
                roles=["mlm:model", "mlm:weights"],
                extra_fields={"mlm:artifact_type": "torch.save"},
            ),
        )


def _add_references(item: pystac.Item, publication: str | None) -> None:
    if publication is None:
        return
    item.stac_extensions.append(_SCI_SCHEMA)
    item.properties["sci:citation"] = publication
    if publication.startswith("https://doi.org/"):
        item.properties["sci:doi"] = publication.removeprefix("https://doi.org/")
    item.add_link(pystac.Link("cite-as", publication))


def model_to_stac(
    config: RunConfig,
    dataset: str,
    *,
    created: datetime | None = None,
    source_root: str = _RAW,
) -> pystac.Item:
    """Describe one configured feature extractor without loading it.

    Args:
        config: Run selecting an annotated packaged preset without constructor overrides.
        dataset: One of the datasets selected by ``config``.
        created: Metadata creation time, not the training-data acquisition time.
        source_root: Raw repository URL including a branch, tag, or commit.

    Returns:
        A STAC 1.1 Item with validated MLM properties and source/configuration assets.

    Raises:
        ValueError: The preset is unannotated, customized, or uses temporal inputs.
    """
    if config.model.target is not None or config.model.kwargs:
        raise ValueError("MLM annotations require a packaged preset without constructor overrides.")
    if dataset not in config.datasets:
        raise ValueError(f"{dataset!r} is not selected by this run.")
    effective, preset = resolve_run_config(config, dataset)
    if preset.mlm is None:
        raise ValueError(f"{config.model.name!r} has no reviewed MLM annotations.")
    if effective.input.time_steps is not None:
        raise ValueError("Initial MLM definitions describe single-image inputs, not time series.")
    preset.validate_normalization(NORMALIZATIONS[effective.input.normalization])
    bench = get_bench_dataset_class(dataset)
    bands = bench.resolve_band_specs(effective.input.bands)
    if len({(b.sensor, b.name) for b in bands}) != len(bands):
        raise ValueError("MLM input bands must have distinct sensor/name pairs.")
    timestamp = created if created is not None else datetime.now(UTC)
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError("Metadata creation time must include a time zone.")
    metadata = preset.mlm
    properties = _model_properties(preset, effective.input, bands)
    item = pystac.Item(
        id=f"{preset.name}--{dataset}",
        geometry=None,
        bbox=None,
        datetime=timestamp,
        properties={
            "title": f"{preset.name} on {dataset}",
            "created": timestamp.isoformat(),
            "keywords": ["embedding", "feature-extraction", "similarity-search"],
            "description": metadata.description,
            "bands": [_band_metadata(b) for b in bands],
        },
    )
    conditioning = _input_details(preset, bands, effective.input)
    if conditioning:
        item.properties["geo-eval:conditioning"] = conditioning
    identity = dumps(
        {
            "model": properties.model_dump(mode="json", by_alias=True),
            "dataset": dataset,
            "conditioning": conditioning,
        },
        sort_keys=True,
    ).encode()
    item.id = f"{item.id}--{sha256(identity).hexdigest()[:12]}"
    MLModelExtension.ext(item, add_if_missing=True).apply(properties)
    if not metadata.pretrained:
        item.properties["mlm:pretrained_source"] = None
    if any(b.wavelength_um is not None for b in bands):
        item.stac_extensions.append(_EO_SCHEMA)
    _add_references(item, metadata.publication)
    item.add_link(
        pystac.Link(
            "related",
            f"{_REPOSITORY}/blob/main/src/geo_eval_harness/datasets/{bench.__module__.rsplit('.', 1)[-1]}.py",
            title=f"Evaluation dataset definition: {dataset} (not pretraining provenance)",
        )
    )
    _add_assets(item, config.model.name, preset, source_root.rstrip("/"))
    return item


def export_model_to_pt2(
    item: pystac.Item,
    model: torch.nn.Module,
    output_file: Path,
    *,
    device: str = "cpu",
) -> pystac.Asset:
    """Export a model with its resolved MLM metadata in a PyTorch PT2 archive.

    Args:
        item: STAC Item created by :func:`model_to_stac`.
        model: Constructed PyTorch model matching the Item's declared input.
        output_file: Path for the packaged PT2 archive.
        device: Device used for export.

    Returns:
        The archive Asset added to ``item``.
    """
    from stac_model.torch.export import export, package

    properties = GeoEvalMLModelProperties.model_validate(item.properties)
    if not properties.input:
        raise ValueError("MLM Item must define at least one model input.")
    input_shape = properties.input[0].input.shape
    item.properties["mlm:total_parameters"] = sum(
        parameter.numel() for parameter in model.parameters()
    )
    item.properties["mlm:framework_version"] = str(torch.__version__)
    properties = GeoEvalMLModelProperties.model_validate(item.properties)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    model_program, transforms_program = export(
        input_shape=input_shape,
        model=model,
        device=device,
    )
    # Export hardware is not a model requirement, and MLM has no CPU accelerator value.
    properties.accelerator = None
    package(
        output_file=output_file,
        model_program=model_program,
        transforms_program=transforms_program,
        metadata_properties=properties,
    )
    item.properties.update(properties.model_dump(mode="json", by_alias=True, exclude_none=True))
    item.properties.pop("mlm:accelerator", None)
    asset = pystac.Asset(
        href=output_file.resolve().as_uri(),
        media_type="application/octet-stream",
        roles=["mlm:model", "mlm:weights"],
        extra_fields={"mlm:artifact_type": "torch.export.save"},
    )
    item.add_asset("export", asset)
    return asset
