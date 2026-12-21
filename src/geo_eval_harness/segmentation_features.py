"""Frozen spatial feature extraction for the sampled-pixel segmentation probe."""

import math
import re
from functools import partial
from numbers import Real
from typing import Self

import torch
import torch.nn as nn
from torch.utils.hooks import RemovableHandle
from torchvision.models.swin_transformer import SwinTransformer

from .config.schema import SegmentationConfig
from .models.interface import forward_model_batch
from .segmentation_probe import _resolve_num_prefix_tokens


def _token_prefix(model: nn.Module) -> int | None:
    declared = _resolve_num_prefix_tokens(model)
    if declared is not None:
        return declared
    for module in model.modules():
        cls = getattr(module, "cls_token", None)
        dist = getattr(module, "dist_token", None)
        if isinstance(cls, torch.Tensor) or isinstance(dist, torch.Tensor):
            return int(isinstance(cls, torch.Tensor)) + int(isinstance(dist, torch.Tensor))
    return None


def _tokens_to_map(
    tokens: torch.Tensor, input_hw: tuple[int, int], prefix: int | None, source: str
) -> torch.Tensor:
    height, width = input_hw
    divisor = math.gcd(height, width)
    h_ratio, w_ratio = height // divisor, width // divisor
    area = h_ratio * w_ratio
    for drop in (0, 1) if prefix is None else (prefix,):
        patches = tokens.shape[1] - drop
        if patches > 0 and patches % area == 0:
            side = math.isqrt(patches // area)
            if side * side * area == patches:
                return (
                    tokens[:, drop:].transpose(1, 2).unflatten(2, (side * h_ratio, side * w_ratio))
                )
    raise ValueError(
        f"{source} returned shape {tuple(tokens.shape)} with num_prefix_tokens={prefix}: "
        f"expected BLC tokens on a patch grid matching the encoded image shape {input_hw}."
    )


def _validate_map(feature: object, images: torch.Tensor, source: str) -> torch.Tensor:
    if not isinstance(feature, torch.Tensor) or feature.ndim != 4:
        raise ValueError(f"{source} must produce a BCHW spatial tensor, not a pooled embedding.")
    if feature.shape[0] != images.shape[0] or feature.device != images.device:
        raise ValueError(f"{source} must preserve the image batch size and device.")
    if not feature.is_floating_point() or feature.numel() == 0 or feature.shape[-2:] == (1, 1):
        raise ValueError(
            f"{source} must produce a non-empty floating-point spatial map, "
            f"not shape {tuple(feature.shape)} with dtype {feature.dtype}."
        )
    return feature.detach()


def _valid_fractions(value: object) -> tuple[float, float]:
    message = "forward_spatial_features must return valid H/W fractions in (0, 1]."
    if not isinstance(value, tuple) or len(value) != 2:
        raise ValueError(message)
    height, width = value
    if (
        not isinstance(height, Real)
        or not isinstance(width, Real)
        or isinstance(height, bool)
        or isinstance(width, bool)
        or not 0 < float(height) <= 1
        or not 0 < float(width) <= 1
    ):
        raise ValueError(message)
    return float(height), float(width)


def _layer_format(name: str, modules: dict[str, nn.Module]) -> str | None:
    path = name
    while True:
        module = modules[name]
        fmt = getattr(module, "output_fmt", None)
        if fmt is not None:
            return str(fmt)
        if isinstance(module, SwinTransformer):
            relative = path.removeprefix(f"{name}.") if name else path
            parent, _, _ = relative.rpartition(".")
            if relative in ("features", "norm") or parent == "features":
                return "NHWC"
        if not name:
            return None
        name = name.rpartition(".")[0]


class FrozenSegmentationFeatures:
    """Return one or more frozen BCHW maps and their valid top-left H/W fractions."""

    def __init__(self, model: nn.Module, config: SegmentationConfig) -> None:
        self._model = model
        self._temporal_pool = config.temporal_pool
        self._hooks: list[RemovableHandle] = []
        self._layers: dict[str, str | None] = {}
        self._features: dict[str, object] = {}
        self._closed = False
        fuse = config.lbfgs is not None and config.lbfgs.fuse_layers
        if fuse and getattr(model, "supports_spatial_layer_fusion", True) is False:
            raise ValueError(
                f"{type(model).__name__} does not support spatial layer fusion: "
                "its intermediate tokens are not aligned to the image grid."
            )
        self._use_dense = not fuse and getattr(model, "supports_spatial_features", False) is True
        if not self._use_dense:
            self._register_layers(config.layers if fuse else config.layers[:1], fuse=fuse)
            self._prefix = _token_prefix(model)
        model.requires_grad_(False)
        model.eval()

    def _register_layers(self, names: list[str], *, fuse: bool) -> None:
        if fuse and len(names) < 2:
            raise ValueError("segmentation.lbfgs.fuse_layers requires at least two hook layers.")
        if not names:
            raise ValueError("Spatial features require a dense adapter or segmentation.layers.")

        modules = dict(self._model.named_modules())
        paths = [name if name in modules else f"backbone.{name}" for name in names]
        missing = [
            name for name, path in zip(names, paths, strict=True) if not path or path not in modules
        ]
        if missing:
            raise ValueError(f"Segmentation layers not found in backbone: {missing}.")
        if len(set(paths)) != len(paths):
            raise ValueError("Segmentation hook layers must refer to distinct modules.")

        self._layers = {path: _layer_format(path, modules) for path in paths}
        residual_pattern = getattr(self._model, "residual_branch_layers", None)
        self._hooks = [
            modules[path].register_forward_hook(
                partial(
                    self._capture,
                    path,
                    residual=isinstance(residual_pattern, str)
                    and bool(re.fullmatch(residual_pattern, name)),
                )
            )
            for name, path in zip(names, paths, strict=True)
        ]

    def _capture(
        self,
        name: str,
        _module: nn.Module,
        inputs: tuple[object, ...],
        output: object,
        *,
        residual: bool,
    ) -> None:
        if residual:
            if (
                not inputs
                or not isinstance(inputs[0], torch.Tensor)
                or not isinstance(output, torch.Tensor)
            ):
                raise ValueError(f"Segmentation residual layer {name!r} must use tensors.")
            if inputs[0].shape != output.shape:
                raise ValueError(f"Segmentation residual layer {name!r} changed tensor shape.")
            output = inputs[0] + output
        self._features[name] = output

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Remove the feature hooks and discard captured activations."""
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
        self._features.clear()
        self._closed = True

    def _dense_maps(self, images: torch.Tensor) -> tuple[list[torch.Tensor], tuple[float, float]]:
        forward = getattr(self._model, "forward_spatial_features", None)
        if not callable(forward):
            raise TypeError(
                "A model declaring supports_spatial_features needs forward_spatial_features."
            )
        result = forward(images)
        if not isinstance(result, tuple) or len(result) != 2:
            raise ValueError(
                "forward_spatial_features must return (BCHW features, valid H/W fractions)."
            )
        feature, fractions = result
        return [_validate_map(feature, images, "forward_spatial_features")], _valid_fractions(
            fractions
        )

    def _hook_map(self, name: str, images: torch.Tensor) -> torch.Tensor:
        source = f"Segmentation layer {name!r}"
        if name not in self._features:
            raise ValueError(f"{source} did not run during the model forward pass.")
        feature = self._features[name]
        if isinstance(feature, torch.Tensor):
            fmt = self._layers[name]
            if feature.ndim == 3:
                to_grid = getattr(self._model, "tokens_to_grid", None)
                if callable(to_grid):
                    return _validate_map(to_grid(feature), images, source)
                if fmt not in (None, "NLC", "BLC"):
                    raise ValueError(
                        f"{source} has unsupported token layout {fmt!r}; expected BLC."
                    )
                h, w = images.shape[-2:]
                target = getattr(self._model, "target_size", None)
                if (
                    isinstance(target, int)
                    and target > 0
                    and getattr(self._model, "auto_resize", True)
                ):
                    h = w = target
                feature = _tokens_to_map(feature, (h, w), self._prefix, source)
            elif feature.ndim == 4:
                layout = getattr(self._model, "feature_layout", None)
                if fmt == "NHWC" or (fmt is None and layout == "nhwc"):
                    feature = feature.permute(0, 3, 1, 2)
                elif fmt not in (None, "NCHW"):
                    raise ValueError(f"{source} has unsupported spatial layout {fmt!r}.")
        return _validate_map(feature, images, source)

    @torch.no_grad()
    def __call__(
        self, images: torch.Tensor, *, doy: torch.Tensor | None = None
    ) -> tuple[list[torch.Tensor], tuple[float, float]]:
        """Extract spatial maps from BCHW images or BTCHW time series on the model device."""
        if self._closed:
            raise RuntimeError("FrozenSegmentationFeatures is closed.")
        if images.ndim not in (4, 5) or images.numel() == 0:
            raise ValueError("Expected non-empty BCHW images or a BTCHW time series.")

        steps = images.shape[1] if images.ndim == 5 else 0
        if steps:
            if getattr(self._model, "snapshot_only", False):
                raise ValueError("This backbone supports snapshots only; drop input.time_steps.")
            images = images.flatten(0, 1)

        self._model.eval()
        if self._use_dense:
            maps, fractions = self._dense_maps(images)
        else:
            self._features.clear()
            try:
                forward_model_batch(self._model, images, doy=doy)
                maps = [self._hook_map(name, images) for name in self._layers]
            finally:
                self._features.clear()
            fractions = (1.0, 1.0)

        if steps:
            maps = [feature.unflatten(0, (-1, steps)) for feature in maps]
            reduce = torch.mean if self._temporal_pool == "mean" else torch.amax
            maps = [reduce(feature, dim=1) for feature in maps]
        return maps, fractions
