"""Timm backbone wrapper for patch-level feature extraction."""

import logging
from dataclasses import dataclass
from typing import Any, override

import timm
import torch
import torch.nn.functional as F
from timm.models import is_model_in_modules

from geo_eval_harness.datasets.base import BandSpec

from ._image_size import resize_to_square
from ._normalization import InputUnit, NormalizationStrategy, bandspec_min_max
from .interface import BenchModel

logger = logging.getLogger(__name__)

_VALID_INPUT_NORMALIZATIONS = ("bands_zscore", "imagenet", "timm_default", "none")

# Wavelength windows (micrometers) identify RGB despite names such as "red" and "b04".
_BLUE_UM = (0.45, 0.515)
_GREEN_UM = (0.515, 0.60)
_RED_UM = (0.60, 0.70)


def _rgb_indices(bands: list[BandSpec], candidates: list[int]) -> list[int] | None:
    """Return the red, green, and blue indices among ``candidates`` if each window has one band."""
    windows = (_RED_UM, _GREEN_UM, _BLUE_UM)
    matches: list[list[int]] = [[], [], []]
    for i in candidates:
        wavelength = bands[i].wavelength_um
        if wavelength is None:
            continue
        for found, (lo, hi) in zip(matches, windows, strict=True):
            if lo <= wavelength < hi:
                found.append(i)
    if any(len(found) != 1 for found in matches):
        return None
    return [found[0] for found in matches]


def _rgb_first_permutation(bands: list[BandSpec]) -> list[int] | None:
    """Return a channel permutation with red/green/blue moved to the front.

    The triplet must be the only band in each red/green/blue wavelength window. When several
    sensors each carry one, such as Planet and Sentinel-2 in DynamicEarthNet, the first sensor in
    band order supplies it. ``None`` if no single triplet exists -- e.g. a SAR-only band set, or
    WorldView-3 whose yellow band shares the red window.
    """
    sensors = dict.fromkeys(band.sensor for band in bands)
    groups = [
        list(range(len(bands))),
        *([i for i, band in enumerate(bands) if band.sensor == sensor] for sensor in sensors),
    ]
    for group in groups:
        rgb_idx = _rgb_indices(bands, group)
        if rgb_idx is not None:
            return rgb_idx + [i for i in range(len(bands)) if i not in rgb_idx]
    return None


def _model_size_kwargs(
    model_name: str, img_size: int | None, *, dynamic_img_size: bool, dynamic_img_pad: bool
) -> dict[str, Any]:
    """Translate the wrapper's image-grid policy to the registered timm backend."""
    options: dict[str, Any] = {} if img_size is None else {"img_size": img_size}
    if dynamic_img_size:
        if is_model_in_modules(model_name, {"swin_transformer", "swin_transformer_v2"}):
            options["strict_img_size"] = False
        else:
            options["dynamic_img_size"] = True
    if dynamic_img_pad:
        options["dynamic_img_pad"] = True
    return options


def _create_backbone(model_name: str, global_pool: str | None, **options: Any) -> torch.nn.Module:
    """Create a headless timm model whose parameters match its checkpoint.

    timm builds a pooled ViT with its final norm behind the pool, which renames the checkpoint's
    norm weights and drops them on load. ViTs therefore keep their own layout and switch pooling
    after construction.
    """
    if global_pool is None or not is_model_in_modules(model_name, {"vision_transformer", "deit"}):
        return timm.create_model(model_name, num_classes=0, global_pool=global_pool, **options)
    backbone: Any = timm.create_model(model_name, num_classes=0, **options)
    backbone.reset_classifier(0, global_pool)
    if backbone.global_pool != global_pool:
        raise ValueError(f"{model_name} does not support global_pool={global_pool!r}.")
    return backbone


@dataclass(frozen=True)
class TimmModelSettings:
    """Validated constructor settings for :class:`TimmPatchBenchModel`."""

    model_name: str
    pretrained: bool = True
    global_pool: str | None = "avg"
    input_normalization: str = "bands_zscore"
    normalize: bool = False
    auto_resize: bool = False
    target_size: int | None = None
    img_size: int | None = None
    dynamic_img_size: bool = False
    dynamic_img_pad: bool = False
    use_cls_token: bool = False

    def __post_init__(self) -> None:
        """Validate settings before importing or constructing a backbone."""
        for name in (
            "pretrained",
            "normalize",
            "auto_resize",
            "dynamic_img_size",
            "dynamic_img_pad",
            "use_cls_token",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a boolean")
        if not self.model_name:
            raise ValueError("model_name must not be empty")
        for name in ("target_size", "img_size"):
            value = getattr(self, name)
            if value is not None:
                if not isinstance(value, int) or isinstance(value, bool):
                    raise TypeError(f"{name} must be an integer")
                if value <= 0:
                    raise ValueError(f"{name} must be positive")
        if self.global_pool not in (None, "", "avg", "max", "avgmax", "catavgmax"):
            raise ValueError(f"unsupported global_pool: {self.global_pool!r}")
        if self.input_normalization not in _VALID_INPUT_NORMALIZATIONS:
            raise ValueError(f"unsupported input_normalization: {self.input_normalization!r}")

    def build(
        self, bands: list[BandSpec], *, normalization: str = "bandspec_zscore"
    ) -> "TimmPatchBenchModel":
        """Construct the wrapper these settings describe."""
        return TimmPatchBenchModel(bands=bands, normalization=normalization, **vars(self))


class TimmPatchBenchModel(BenchModel):
    """BenchModel wrapper for any timm backbone.

    Args:
        bands: Ordered :class:`BandSpec` list (channel count = ``len(bands)``).
        model_name: Any timm model name (e.g. ``"resnet50"``,
            ``"convnext_small"``, ``"vit_base_patch16_224"``).
        pretrained: Load pretrained weights when available.
        normalize: If ``True``, L2-normalize the output embedding.
        global_pool: Global pooling strategy for timm headless models.
        use_cls_token: Use the class token instead of averaging patch tokens; rejected for
            backbones without a class token.
        auto_resize: If ``True``, bilinearly resize each batch to ``target_size``.
        target_size: Square target size; defaults to ``img_size`` when that is set, else
            auto-inferred from ``backbone.default_cfg["input_size"]``. Flexible backbones may
            use an explicit resize target different from ``img_size``.
        img_size: Build the backbone for this square input size (passed to
            ``timm.create_model``). Needed by fixed-size backbones such as Swin to
            run at a size other than their pretrained one; ``None`` keeps timm's default.
        dynamic_img_size: Use the backend's dynamic transformer grid handling. Swin pads
            attention windows; other supported transformers interpolate position embeddings.
        dynamic_img_pad: Pad partial patches for supported ViTs; use with ``dynamic_img_size``.
        input_normalization: One of ``"bands_zscore"`` (default; per-channel
            z-score using :class:`BandSpec` statistics — correct for raw
            remote-sensing data of any channel count), ``"imagenet"``
            (per-channel rescale to ``[0, 1]`` using ``BandSpec.{min, max}``,
            then ``(x - mean) / std`` with ImageNet RGB stats; refuses to
            instantiate when ``len(bands) != 3``), ``"timm_default"`` (same
            shape as ``"imagenet"`` but reads ``backbone.default_cfg``'s
            ``mean``/``std``; also requires ``len(bands) == 3``), or
            ``"none"`` (identity).
    """

    _rgb_mean: torch.Tensor
    _rgb_std: torch.Tensor
    _band_min: torch.Tensor
    _band_range: torch.Tensor

    #: Constructor kwargs come from user YAML; these settings validate their values before the
    #: backbone is built.
    validated_settings = TimmModelSettings

    def __init__(  # noqa: PLR0913 - public YAML options
        self,
        bands: list[BandSpec],
        *,
        model_name: str,
        pretrained: bool = True,
        normalize: bool = False,
        global_pool: str | None = "avg",
        auto_resize: bool = False,
        target_size: int | None = None,
        img_size: int | None = None,
        dynamic_img_size: bool = False,
        dynamic_img_pad: bool = False,
        use_cls_token: bool = False,
        input_normalization: str = "bands_zscore",
        normalization: NormalizationStrategy | str = NormalizationStrategy.BANDSPEC_ZSCORE,
        **_kwargs: object,
    ) -> None:
        # Set pretraining stats before BenchModel builds its model_native normalizer.
        self.set_pretrain_stats(bands, model_name)

        super().__init__(bands=bands, normalization=normalization, **_kwargs)

        self.model_name = model_name
        self.pretrained = pretrained
        self.normalize = normalize
        self.auto_resize = auto_resize
        # Fixed-size backbones (e.g. Swin built with img_size) only accept this input size.
        self.probe_input_size = img_size
        self.use_cls_token = use_cls_token
        self.input_normalization = input_normalization
        self._validate_input_normalization()

        if self.use_cls_token and global_pool != "":
            global_pool = ""

        size_kwargs = _model_size_kwargs(
            model_name, img_size, dynamic_img_size=dynamic_img_size, dynamic_img_pad=dynamic_img_pad
        )
        self.backbone = _create_backbone(
            model_name,
            global_pool,
            pretrained=pretrained,
            in_chans=self.num_channels,
            **size_kwargs,
        )
        if getattr(self.backbone, "output_fmt", None) == "NHWC":
            self.feature_layout = "nhwc"
        has_cls_token = getattr(self.backbone, "cls_token", None) is not None
        if use_cls_token and not has_cls_token:
            raise ValueError(f"{model_name} has no class token, so use_cls_token is unsupported.")
        self._num_prefix_tokens = getattr(self.backbone, "num_prefix_tokens", int(has_cls_token))

        # timm.models._manipulate.adapt_input_conv tiles [R, G, B] weights for extra channels.
        # Put physical RGB first to match the weights; native S2 order is blue/green/red.
        self._channel_perm: list[int] | None = None
        if self.pretrained and self.num_channels != 3:
            self._channel_perm = _rgb_first_permutation(self.bands)

        default_cfg = getattr(self.backbone, "default_cfg", {}) or {}
        cfg_input_size = default_cfg.get("input_size", None)
        patch_embed = getattr(self.backbone, "patch_embed", None)
        strict_img_size = getattr(patch_embed, "strict_img_size", False)
        inferred_size: int | None = None
        if img_size is not None:
            # timm keeps the pretrained size in default_cfg when img_size is overridden.
            inferred_size = img_size
        elif isinstance(cfg_input_size, (list, tuple)) and len(cfg_input_size) == 3:
            inferred_size = int(cfg_input_size[1])
        self.target_size = int(target_size) if target_size is not None else inferred_size
        if (
            img_size is not None
            and strict_img_size
            and auto_resize
            and self.target_size != img_size
        ):
            raise ValueError(
                f"{model_name} img_size={img_size} needs target_size={img_size} "
                f"(or auto_resize: false), got target_size={self.target_size}."
            )

        if self.auto_resize and self.target_size is None:
            logger.warning(
                "auto_resize=True but target_size could not be inferred for %s; "
                "disabling auto-resize.",
                model_name,
            )
            self.auto_resize = False

        self.register_rgb_normalization(default_cfg)

    def set_pretrain_stats(self, bands: list[BandSpec], model_name: str) -> None:
        """Set RGB statistics before BenchModel creates its normalizer."""
        if len(bands) == 3:
            cfg = timm.get_pretrained_cfg(model_name)
            if cfg is None:
                raise RuntimeError(
                    f"timm has no pretrained cfg for {model_name!r}; check the "
                    f"model name (was the wrapper called with a fake/scratch model?)."
                )
            if cfg.mean is not None and cfg.std is not None:
                self.expected_input_unit = InputUnit.REFLECTANCE_0_1
                self.pretrain_mean = list(cfg.mean)
                self.pretrain_std = list(cfg.std)

    def register_rgb_normalization(self, default_cfg: dict[str, Any]) -> None:
        """Register fixed RGB statistics and dataset ranges as buffers."""
        if self.input_normalization in ("imagenet", "timm_default"):
            if self.num_channels != 3:
                raise ValueError(
                    f"input_normalization={self.input_normalization!r} requires 3 input "
                    f"channels (the ImageNet RGB stats are 3-D); got {self.num_channels}. "
                    "Use 'bands_zscore' for multispectral data."
                )

            if self.input_normalization == "imagenet":
                cfg_mean = (0.485, 0.456, 0.406)
                cfg_std = (0.229, 0.224, 0.225)
            else:
                cfg_mean = default_cfg.get("mean")
                cfg_std = default_cfg.get("std")
                if cfg_mean is None or cfg_std is None:
                    raise ValueError(
                        f"input_normalization='timm_default' but timm '{self.model_name}' has no "
                        "default_cfg mean/std — pick a different normalization mode."
                    )

            mean = torch.tensor(cfg_mean, dtype=torch.float32).view(1, 3, 1, 1)
            std = torch.tensor(cfg_std, dtype=torch.float32).view(1, 3, 1, 1)
            self.register_buffer("_rgb_mean", mean)
            self.register_buffer("_rgb_std", std)

            spec_min, spec_range = bandspec_min_max(self.bands)
            self.register_buffer("_band_min", spec_min)
            self.register_buffer("_band_range", spec_range)

    def _validate_input_normalization(self) -> None:
        if self.input_normalization not in _VALID_INPUT_NORMALIZATIONS:
            raise ValueError(
                f"input_normalization must be one of {_VALID_INPUT_NORMALIZATIONS}, "
                f"got {self.input_normalization!r}."
            )
        if (
            self.input_normalization != "bands_zscore"
            and self.normalization is not NormalizationStrategy.BANDSPEC_ZSCORE
            and not (
                self.input_normalization == "none"
                and self.normalization is NormalizationStrategy.IDENTITY
            )
        ):
            raise ValueError(
                f"input_normalization={self.input_normalization!r} conflicts with "
                f"normalization={self.normalization.value!r}; leave input_normalization at "
                "'bands_zscore' to use BenchModel normalization strategies."
            )

    @property
    @override
    def effective_normalization(self) -> str:
        """Return the normalization policy actually applied to inputs."""
        if self.input_normalization == "bands_zscore":
            return super().effective_normalization
        if self.input_normalization == "none":
            return NormalizationStrategy.IDENTITY.value
        return self.input_normalization

    @override
    def normalize_inputs(self, images: torch.Tensor) -> torch.Tensor:
        """Apply the configured normalization policy."""
        mode = self.input_normalization
        if mode == "bands_zscore":
            return super().normalize_inputs(images)
        if mode == "none":
            return images
        # ImageNet/timm statistics expect [0, 1] inputs, so rescale raw bands first.
        band_min = self._band_min.to(dtype=images.dtype)
        band_range = self._band_range.to(dtype=images.dtype)
        scaled = (images - band_min) / band_range
        mean = self._rgb_mean.to(dtype=images.dtype)
        std = self._rgb_std.to(dtype=images.dtype)
        return (scaled - mean) / std

    def _permute_channels(self, images: torch.Tensor) -> torch.Tensor:
        """Reorder input channels so red/green/blue lead, if identifiable."""
        if self._channel_perm is None:
            return images
        return images[:, self._channel_perm, :, :]

    @override
    def _forward_patch_features(
        self,
        images: torch.Tensor,
    ) -> torch.Tensor:
        """Return pooled patch embeddings of shape ``(B, K)`` from normalized inputs."""
        images = self._permute_channels(images)
        if self.auto_resize:
            images = resize_to_square(images, self.target_size)
        x = self.backbone(images)

        # timm returns (B, C) for pooled models, a 4D feature map or (B, N, C) tokens otherwise.
        if x.ndim == 4:
            if self.feature_layout == "nhwc":
                x = x.permute(0, 3, 1, 2)
            x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        elif x.ndim == 3:
            x = x[:, 0] if self.use_cls_token else x[:, self._num_prefix_tokens :].mean(dim=1)

        if self.normalize:
            x = F.normalize(x, p=2, dim=-1)

        return x
