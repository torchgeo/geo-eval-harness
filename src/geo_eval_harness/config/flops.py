"""Strict settings for synthetic backbone and probe compute measurements."""

from typing import Literal, Self

from pydantic import Field, StrictBool, StrictInt, StrictStr, field_validator, model_validator

from ..datasets import list_datasets
from .presets import ModelPreset, load_model_preset, merge_settings
from .schema import (
    Device,
    ModelConfig,
    OutputPaths,
    SchemaVersion,
    SegmentationConfig,
    StrictModel,
)

type BandConfig = Literal["rgb", "s2", "all"]
type Head = Literal["linear", "conv_block", "fpn", "dpt", "patch_linear", "upernet", "unet"]


def _band_configs() -> list[BandConfig]:
    """Return independently mutable default input selections."""
    return ["rgb", "s2"]


def flops_band_inputs(
    preset: ModelPreset, *, multispectral: Literal["s2", "all"] = "s2"
) -> tuple[str, list[BandConfig]]:
    """Choose synthetic inputs from the checkpoint bands or the model's declared modality."""
    kwargs = preset.kwargs
    if (
        preset.target.startswith("geo_eval_harness.models.TorchGeo")
        and {"weights_class", "weights_member"} <= kwargs.keys()
    ):
        from ..models._torchgeo_bands import S1_BANDS, checkpoint_band_order
        from ..models.torchgeo_models import _resolve_torchgeo_weights

        weights = _resolve_torchgeo_weights(kwargs["weights_class"], kwargs["weights_member"])
        order = checkpoint_band_order(weights.meta)
        if order:
            return ("kuro_siwo" if order == S1_BANDS else "cloudsen12"), ["all"]
    modality = kwargs.get("modality")
    if modality in ("s1", "S1GRD", "S1RTC"):
        return "kuro_siwo", ["all"]
    if modality == "S2L2A":
        return "cloudsen12", [multispectral]
    if preset.flops_band_config == "sar":
        return "kuro_siwo", ["all"]
    if preset.flops_band_config is not None:
        return "cloudsen12", [preset.flops_band_config]
    return "cloudsen12", ["rgb"] if modality == "RGB" else ["rgb", multispectral]


def _heads() -> list[Head]:
    """Return the default multi-scale segmentation heads."""
    return ["fpn", "dpt"]


class FlopsRuntimeConfig(StrictModel):
    """Device and reproducible model initialization."""

    device: Device = "cuda"
    seed: StrictInt = 0
    verbose: StrictBool = True


class FlopsInputConfig(StrictModel):
    """Synthetic input shape and metadata, never actual dataset samples.

    ``s2`` means all bands from ``band_source``.
    The model selects the default source and band configuration.
    """

    band_source: StrictStr = "cloudsen12"
    band_configs: list[BandConfig] = Field(default_factory=_band_configs, min_length=1)
    image_size: StrictInt = Field(default=224, gt=0)
    normalization: Literal["dataset", "model", "minmax", "minmax_zscore", "none"] = "dataset"

    @field_validator("band_source")
    @classmethod
    def validate_source(cls, value: str) -> str:
        """Reject blank metadata sources."""
        if not value.strip():
            raise ValueError("band_source must not be blank")
        if value not in list_datasets():
            raise ValueError(f"unknown band_source: {value!r}")
        return value

    @field_validator("band_configs")
    @classmethod
    def validate_bands(cls, value: list[BandConfig]) -> list[BandConfig]:
        """Reject repeated measurements."""
        if len(set(value)) != len(value):
            raise ValueError("band_configs must not contain duplicates")
        return value


class FlopsClassificationConfig(StrictModel):
    """Classification probe accounting on the measured embedding width."""

    head: Literal["linear", "mlp"] = "linear"
    num_classes: StrictInt = Field(default=10, gt=0)


class FlopsSegmentationConfig(StrictModel):
    """Head sweep and shared benchmark probe settings.

    An empty head or band selection disables segmentation. ``probe.layers``
    inherits model/dataset defaults unless explicitly supplied, including ``[]``.
    Each selected head replaces ``probe.head`` for its measurement.
    """

    heads: list[Head] = Field(default_factory=_heads)
    band_configs: list[BandConfig] = Field(default_factory=_band_configs)
    num_classes: StrictInt = Field(default=4, gt=0)
    neck_policy: Literal["preset", "auto"] = "preset"
    probe: SegmentationConfig = Field(default_factory=SegmentationConfig)

    @field_validator("heads", "band_configs")
    @classmethod
    def validate_unique(cls, value: list[str]) -> list[str]:
        """Reject repeated sweep cells while allowing an empty selection."""
        if len(set(value)) != len(value):
            raise ValueError("selections must not contain duplicates")
        return value


class FlopsTimingConfig(StrictModel):
    """Batch-sensitive timing; FLOPs always counts a single sample."""

    batch_size: StrictInt = Field(default=64, gt=0)
    n_warmup: StrictInt = Field(default=3, ge=0)
    n_measure: StrictInt = Field(default=20, gt=0)


class FlopsOutputConfig(OutputPaths):
    """Append-only CSV with the established per-cell resume keys."""

    resume: StrictBool = True


class FlopsConfig(StrictModel):
    """Complete synthetic compute measurement, independent of image evaluation."""

    schema_version: SchemaVersion = 1
    model: ModelConfig
    runtime: FlopsRuntimeConfig = Field(default_factory=FlopsRuntimeConfig)
    input: FlopsInputConfig = Field(default_factory=FlopsInputConfig)
    classification: FlopsClassificationConfig = Field(default_factory=FlopsClassificationConfig)
    segmentation: FlopsSegmentationConfig = Field(default_factory=FlopsSegmentationConfig)
    timing: FlopsTimingConfig = Field(default_factory=FlopsTimingConfig)
    output: FlopsOutputConfig = Field(default_factory=FlopsOutputConfig)

    @model_validator(mode="after")
    def validate_segmentation_band_configs(self) -> Self:
        """Require segmentation band configs to be a subset of input band configs."""
        if (
            "band_configs" not in self.input.model_fields_set
            or "band_configs" not in self.segmentation.model_fields_set
        ):
            return self
        extra = [
            band for band in self.segmentation.band_configs if band not in self.input.band_configs
        ]
        if extra:
            raise ValueError(
                f"segmentation.band_configs {extra} must be a subset of "
                f"input.band_configs {self.input.band_configs}"
            )
        return self

    def resolve(self) -> tuple[Self, ModelPreset]:
        """Apply model/dataset defaults beneath explicit YAML or CLI settings."""
        preset = load_model_preset(self.model, seed=self.runtime.seed)
        source, bands = flops_band_inputs(preset)
        explicit_input = self.input.model_dump(exclude_unset=True)
        source = explicit_input.get("band_source", source)
        preset = preset.for_dataset(source)
        # Explicit constructor options also take precedence over dataset overrides.
        preset = preset.model_copy(update={"kwargs": {**preset.kwargs, **self.model.kwargs}})
        inputs = preset.input.model_dump(exclude_unset=True)
        # Native-size presets have no synthetic dataset dimensions; retain the 224 default.
        if inputs.get("image_size") is None:
            inputs.pop("image_size", None)
        defaults = {
            "input": {
                "band_source": source,
                "band_configs": bands,
                **{k: inputs[k] for k in ("image_size", "normalization") if k in inputs},
            },
            "segmentation": {
                "band_configs": explicit_input.get("band_configs", bands),
                "probe": preset.segmentation.model_dump(exclude_unset=True),
            },
        }
        effective = self.model_validate(merge_settings(defaults, self.model_dump_yaml()))
        probe = effective.segmentation.probe
        if probe.lora_rank is not None and probe.lora_target_modules is None:
            raise ValueError(
                "segmentation.probe.lora_rank requires segmentation.probe.lora_target_modules; "
                f"{preset.name!r} does not define LoRA target modules"
            )
        preset_input = preset.input.model_copy(update={"image_size": effective.input.image_size})
        kwargs = dict(preset.kwargs)
        if (
            "image_size" in explicit_input
            and "target_size" not in self.model.kwargs
            and "auto_resize" not in self.model.kwargs
            and (
                kwargs.get("auto_resize") is True
                or (kwargs.get("auto_resize", True) and kwargs.get("target_size") is not None)
            )
        ):
            kwargs["target_size"] = effective.input.image_size
        return effective, preset.model_copy(update={"input": preset_input, "kwargs": kwargs})
