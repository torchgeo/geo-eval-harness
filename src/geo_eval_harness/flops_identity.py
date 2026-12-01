"""Identify synthetic compute measurements and their hardware."""

import hashlib
import json
from functools import cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Literal

import torch

from geo_eval_harness.config.flops import FlopsConfig
from geo_eval_harness.config.presets import ModelPreset
from geo_eval_harness.devices import gpu_name

KEY_COLUMNS = ("name", "band_config", "image_size", "task", "head_type", "config_hash")

# flops writes catalog or custom. The curated results/compute_cost.csv also labels rows without
# a config_hash legacy_unverified, and AnySat classification with an 80 m Sentinel-2 patch
# s2_patch80_reference.
type MeasurementVariant = Literal["catalog", "custom", "legacy_unverified", "s2_patch80_reference"]


@cache
def source_fingerprint() -> str:
    """Identify the implementation and model definitions used for a measurement."""
    root = Path(__file__).parent
    digest = hashlib.sha256()
    for path in sorted([*root.rglob("*.py"), *root.rglob("*.yaml")]):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _package_versions() -> dict[str, str | None]:
    packages: dict[str, str | None] = {
        name: version(name) for name in ("torch", "timm", "torchgeo", "transformers")
    }
    for name in ("olmoearth-pretrain-minimal", "terratorch"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:  # allow-except: these model backends are optional
            packages[name] = None
    return packages


def measurement_metadata(
    config: FlopsConfig, preset: ModelPreset, device: torch.device
) -> dict[str, Any]:
    """Bind resume to the resolved settings, model options, and GPU model."""
    hardware = gpu_name(device)
    values = config.model_dump(mode="json", exclude={"output"})
    values["runtime"].pop("verbose", None)
    values["segmentation"].pop("heads")
    values["segmentation"]["probe"].pop("head")
    identity = {
        "config": values,
        "preset": preset.model_dump(mode="json"),
        "gpu_name": hardware,
        "package_versions": _package_versions(),
        "source_hash": source_fingerprint(),
    }
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    variant: MeasurementVariant = (
        "catalog" if config.model.target is None and not config.model.kwargs else "custom"
    )
    return {
        "config_hash": digest,
        "band_source": config.input.band_source,
        "model_preset": config.model.name,
        "normalization": config.input.normalization,
        "device": str(device),
        "gpu_name": hardware,
        "torch_version": torch.__version__,
        "source_hash": identity["source_hash"],
        "package_versions": json.dumps(identity["package_versions"], sort_keys=True),
        "precision": "float32",
        "flops_convention": "one multiply-add is two operations",
        "flops_coverage": "registered operators only; total coverage unverified",
        "warmup": config.timing.n_warmup,
        "measurements": config.timing.n_measure,
        "measurement_variant": variant,
    }


def cell_key(metadata: dict[str, Any], task: str, head: str = "") -> tuple[object, ...]:
    """Return the stored identity for one task and head at the measured image size."""
    row = {**metadata, "task": task, "head_type": head}
    return tuple(row[column] for column in KEY_COLUMNS)
