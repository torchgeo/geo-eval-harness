"""Resolve annotated model presets and dataset metadata into STAC MLM Items.

Install the ``mlm`` extra before importing this module. Resolution does not construct
models, read samples, or download checkpoints.
"""

from datetime import UTC, datetime
from hashlib import sha256
from importlib import import_module
from json import dumps
from typing import Any

import pystac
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
        "pre_processing_function": None,
    }
    if settings.normalization == "dataset":
        data["value_scaling"] = [
            {"type": "z-score", "mean": b.mean, "stddev": max(b.std, 1e-8)} for b in bands
        ]
    elif settings.normalization == "minmax" and all(b.max - b.min >= 1e-8 for b in bands):
        data["value_scaling"] = [
            {"type": "min-max", "minimum": b.min, "maximum": b.max} for b in bands
        ]
    elif settings.normalization != "none":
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
    if "weights_class" in preset.kwargs:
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
    properties = MLModelProperties.model_validate(
        {
            "name": preset.name,
            "architecture": metadata.architecture,
            "framework": "PyTorch",
            "tasks": ["similarity-search"],
            "pretrained": metadata.pretrained,
            "pretrained_source": metadata.pretrained_source,
            "input": [_model_input(preset, effective.input, bands)],
            "output": [
                {
                    "name": "embeddings",
                    "description": "Pooled features, not class probabilities or a segmentation map.",
                    "tasks": ["similarity-search"],
                    "bands": [],
                    "result": {
                        "shape": [-1, metadata.output_size],
                        "dim_order": ["batch", "features"],
                        "data_type": "float32",
                    },
                }
            ],
        }
    )
    item = pystac.Item(
        id=f"{preset.name}--{dataset}",
        geometry=None,
        bbox=None,
        datetime=timestamp,
        properties={
            "title": f"{preset.name} on {dataset}",
            "description": metadata.description,
            "bands": [_band_metadata(b) for b in bands],
            "geo-eval:configuration": {
                "model": {
                    "name": config.model.name,
                    "target": preset.target,
                    "kwargs": preset.kwargs,
                },
                "input": effective.input.model_dump(mode="json"),
                "seed": effective.runtime.seed,
            },
            "geo-eval:dataset": {
                "name": dataset,
                "role": "evaluation",
                "task": bench.task,
                "num_classes": bench.num_classes,
            },
            "geo-eval:preprocessing_embedded": True,
            "geo-eval:conditioning": _input_details(preset, bands, effective.input),
            "geo-eval:datetime_role": "metadata-creation",
        },
    )
    identity = dumps(item.properties["geo-eval:configuration"], sort_keys=True).encode()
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
