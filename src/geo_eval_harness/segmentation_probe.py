"""Segmentation probe: multi-scale frozen-backbone feature extraction and head training."""

import logging
import math
import re
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any, Self, cast, override

import torch
import torch.nn as nn
from torch.utils.data import Dataset

from geo_eval_harness.config.schema import NECK_HEADS, Adaptation, SegmentationConfig
from geo_eval_harness.devices import float64_device
from geo_eval_harness.models import anyup
from geo_eval_harness.models.interface import forward_model_batch
from geo_eval_harness.models.segmentation_heads import (
    ConvBlockHead,
    DPTHead,
    FeatureStandardizer,
    FPNHead,
    LinearHead,
    NeckedHead,
    PatchLinearHead,
    StandardizedHead,
    SweepPatchLinearHead,
    UNetHead,
    UPerNetHead,
    ViTNeck,
    crop_or_pad,
    feature_moments,
)

if TYPE_CHECKING:
    from geo_eval_harness.datasets.sample_cache import BatchLoader

logger = logging.getLogger(__name__)

#: Largest share of an epoch's training batches, or of the samples that fit the feature
#: standardizer, that may be skipped for non-finite backbone features.
MAX_NONFINITE_FRACTION = 0.05
FLOAT32_HINT = (
    'To run in float32, set amp: "off" under segmentation. '
    "If caching features, also set cache_dtype: float32."
)

# Leave room for decoder activations when placing a feature cache on CUDA.
_CACHE_HEADROOM_BYTES = 6 * 2**30

#: Heads built as ``Head(channels_list, num_classes, hidden_dim=...)``.
_HIDDEN_DIM_HEADS: dict[str, type[nn.Module]] = {
    "conv_block": ConvBlockHead,
    "fpn": FPNHead,
    "dpt": DPTHead,
    "upernet": UPerNetHead,
    "unet": UNetHead,
}


class NonFiniteFeaturesError(FloatingPointError):
    """Backbone features contain ``inf`` or ``NaN``, for example after a float16 overflow.

    Raised before the head runs, so the head's normalization statistics stay untouched.
    """


def check_finite_features(features: list[torch.Tensor]) -> None:
    """Raise :class:`NonFiniteFeaturesError` if any feature map has a non-finite value."""
    if not all(bool(torch.isfinite(f).all()) for f in features):
        raise NonFiniteFeaturesError(
            f"Backbone features are not finite (float16 overflow?). {FLOAT32_HINT}"
        )


def _finite_samples(features: list[torch.Tensor]) -> torch.Tensor:
    """Return a ``(N,)`` mask of the samples whose features are finite in every layer."""
    return torch.stack([torch.isfinite(f).flatten(1).all(dim=1) for f in features]).all(dim=0)


def _neck_output_channels(neck: str, channels: list[int]) -> list[int]:
    """Channels the head receives after the neck.

    A single-layer ViT neck builds four pyramid levels from that one map, and ``vit_fine``
    projects a wider finest map to the trunk width.
    """
    if neck == "vit" and len(channels) == 1:
        return channels * 4
    if neck == "vit_fine":
        return [channels[0]] * len(channels)
    return channels


def _resolve_num_prefix_tokens(backbone: nn.Module) -> int | None:
    """Find a declared ``num_prefix_tokens`` in the backbone, or return ``None``.

    Search the module tree because timm models may be nested under ``.backbone``.
    Non-timm token models must declare their own count.

    DINOv3 has 1 CLS token and 4 register tokens, giving ``(B, 261, 1024)`` at 256 px.
    Removing only CLS leaves no square patch grid.
    """
    for module in backbone.modules():
        n = getattr(module, "num_prefix_tokens", None)
        if isinstance(n, int) and n >= 0:
            return n
    return None


class CachedFeaturesDataset(Dataset[tuple[list[torch.Tensor], torch.Tensor]]):
    """Backbone features and masks cached in RAM.

    ``layer_tensors[li]`` holds contiguous ``(N, C, H, W)`` features, float16 by default.
    ``masks`` is an ``(N, H, W)`` long tensor.
    :meth:`GPUTensorCache.from_cached` transfers whole layers, avoiding per-sample Python work.

    Each ``__getitem__`` returns a ``(features, mask)`` tuple.

    Args:
        layer_tensors: Per-layer ``(N, C, H, W)`` feature tensors.
        masks: ``(N, H, W)`` integer segmentation mask tensor.
    """

    def __init__(
        self,
        layer_tensors: list[torch.Tensor],
        masks: torch.Tensor,
    ) -> None:
        self.layer_tensors = layer_tensors
        self.masks = masks

    def __len__(self) -> int:
        return self.masks.shape[0]

    @override
    def __getitem__(self, index: int) -> tuple[list[torch.Tensor], torch.Tensor]:
        return [t[index] for t in self.layer_tensors], self.masks[index]


class GPUTensorCache:
    """Cached features and masks kept together on CPU or CUDA.

    Build with :meth:`from_cached` to avoid copying or stacking features each batch.
    Use :meth:`shuffled_batches` for training and :meth:`ordered_batches` for evaluation.

    Args:
        layer_tensors: Contiguous ``(N, C, H, W)`` tensors, one per hooked layer on ``device``.
        masks: ``(N, H, W)`` long tensor on the target device.
        device: The device these tensors live on.
    """

    def __init__(
        self,
        layer_tensors: list[torch.Tensor],
        masks: torch.Tensor,
        device: torch.device | str,
    ) -> None:
        self.layer_tensors = layer_tensors
        self.masks = masks
        self.device = device

    def __len__(self) -> int:
        return self.masks.shape[0]

    @classmethod
    def from_cached(
        cls,
        cache: "CachedFeaturesDataset",
        device: torch.device | str,
        *,
        amp: bool = True,
    ) -> "GPUTensorCache":
        """Place cached features on ``device``, using CPU if CUDA memory is insufficient.

        Args:
            cache: CPU-resident cached features.
            device: Target device.
            amp: Keep each layer's cached dtype on CUDA; ``False`` converts to float32.

        Returns:
            A cache on the selected storage device, with dtype determined by ``device`` and ``amp``.
        """
        target_device = torch.device(device)
        dtype = None if amp and target_device.type == "cuda" else torch.float32
        if target_device.type == "cuda":
            needed = sum(
                t.numel() * torch.empty((), dtype=dtype or t.dtype).element_size()
                for t in cache.layer_tensors
            )
            needed += cache.masks.numel() * torch.empty((), dtype=torch.long).element_size()
            free, _ = torch.cuda.mem_get_info(target_device)
            free += torch.cuda.memory_reserved(target_device) - torch.cuda.memory_allocated(
                target_device
            )
            if needed > free - _CACHE_HEADROOM_BYTES:
                logger.info("Keeping %.1f GiB of cached features in host memory", needed / 2**30)
                target_device = torch.device("cpu")
        layer_tensors = [t.to(target_device, dtype=dtype) for t in cache.layer_tensors]
        masks = cache.masks.to(target_device, dtype=torch.long)
        return cls(layer_tensors, masks, target_device)

    def shuffled_batches(
        self, batch_size: int, *, shuffle_device: torch.device | str | None = None
    ) -> Iterator[tuple[list[torch.Tensor], torch.Tensor]]:
        """Yield random mini-batches, drawing the permutation on ``shuffle_device`` if given."""
        rng_device = self.device if shuffle_device is None else shuffle_device
        idx = torch.randperm(len(self), device=rng_device).to(self.device)
        for start in range(0, len(self), batch_size):
            b = idx[start : start + batch_size]
            yield [t[b] for t in self.layer_tensors], self.masks[b]

    def ordered_batches(self, batch_size: int) -> Iterator[tuple[list[torch.Tensor], torch.Tensor]]:
        """Yield *(features, masks)* mini-batches in sequential order."""
        for start in range(0, len(self), batch_size):
            s = slice(start, start + batch_size)
            yield [t[s] for t in self.layer_tensors], self.masks[s]


class SegmentationProbe(nn.Module):
    """Predict per-pixel class logits from selected backbone feature layers.

    All heads, including ``DPTHead``, expect coarse-to-fine layers, deepest/lowest resolution first.
    For ResNet, use ``["layer4", "layer3", "layer2", "layer1"]``.

    Args:
        backbone: Feature extractor, either a raw backbone or a ``BenchModel`` wrapper.
        layer_names: Unique module names in coarse-to-fine order. Omit one leading
            ``backbone.`` from the paths returned by ``named_modules()``.
        num_classes: Number of segmentation output classes.
        freeze_backbone: If ``True`` (default), backbone parameters are frozen
            and the backbone runs in eval mode during inference.
        head_type: Decoder architecture — one of ``"linear"``, ``"conv_block"``,
            ``"fpn"``, ``"dpt"``, ``"patch_linear"``, ``"upernet"``, ``"unet"``.
        hidden_dim: Hidden channel dimension for ``conv_block``, ``fpn``,
            ``dpt``, ``upernet``, and ``unet`` heads (default 256).
        neck: ``"none"`` (default) or a :class:`~geo_eval_harness.models.ViTNeck` before a
            ``linear``, ``fpn``, ``upernet``, or ``unet`` head. ``"vit"`` builds a pyramid
            from one map or four maps at the same resolution. ``"vit_fine"`` takes four maps:
            the first three share a resolution and the fourth supplies the finest level.
            Both variants require the same channel count across all input maps.
        neck_norm: Per-level input normalization of the ViT neck, ``"layernorm"`` (default) or
            ``"none"``.
        head_dropout: Channel dropout (``nn.Dropout2d``, as mmsegmentation's UPerHead) before the
            UPerNet classifier; ``0`` (default) adds none.
        upsampler: ``"none"`` (default) or ``"anyup"``. ``"anyup"`` (UPerNet only) puts frozen
            pretrained AnyUp between the fused features and the classifier, guided by the input's
            RGB bands (see :class:`~geo_eval_harness.models.anyup.AnyUpClassifier`).
        sweep_heads: With ``head_type="patch_linear"``, train this many independent probes at
            once as a ``SweepPatchLinearHead`` (one per learning-rate x weight-decay cell).
            ``0`` (default) builds a single ``PatchLinearHead``.
        feature_standardize: Z-score each hooked feature channel with statistics fit on the
            training split (:meth:`fit_standardizer`) before the head. Frozen backbones only.
        amp: Use CUDA float16 autocast for uncached frozen backbone passes. Cached features
            are extracted in float32 regardless of this setting.
    """

    def __init__(  # noqa: PLR0913 -- Public constructor options.
        self,
        backbone: nn.Module,
        layer_names: list[str],
        num_classes: int,
        *,
        freeze_backbone: bool = True,
        head_type: str = "linear",
        hidden_dim: int | None = None,
        temporal_pool: str = "mean",
        neck: str = "none",
        neck_norm: str = "layernorm",
        upsampler: str = "none",
        head_dropout: float = 0.0,
        sweep_heads: int = 0,
        feature_standardize: bool = False,
        amp: bool = True,
        backbone_batch_size: int | None = None,
    ) -> None:
        super().__init__()
        self.amp = amp
        self.backbone_batch_size = backbone_batch_size
        if temporal_pool not in ("mean", "max"):
            raise ValueError(f"temporal_pool must be 'mean' or 'max', got {temporal_pool!r}")
        self.temporal_pool = temporal_pool
        self.backbone = backbone
        self.layer_names = layer_names
        self.freeze_backbone = freeze_backbone
        self.head_type = head_type

        self._features: dict[str, torch.Tensor] = {}
        self.hooks: list[Any] = []

        self.register_hooks()

        if self.freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
            self.backbone.eval()

        self.channels_list = self._dry_run_channels()
        hdim = hidden_dim or 256

        neck_channels = _neck_output_channels(neck, self.channels_list)
        self.head: nn.Module
        if head_type == "linear":
            self.head = LinearHead(neck_channels, num_classes)
        elif head_type in _HIDDEN_DIM_HEADS:
            self.head = _HIDDEN_DIM_HEADS[head_type](neck_channels, num_classes, hidden_dim=hdim)
        elif head_type == "patch_linear":
            self.head = (
                SweepPatchLinearHead(self.channels_list, num_classes, sweep_heads)
                if sweep_heads
                else PatchLinearHead(self.channels_list, num_classes)
            ).to(self._backbone_device())
            dry_run_features = [
                torch.zeros(
                    (1, channels, height, width),
                    device=self._backbone_device(),
                )
                for channels, (height, width) in zip(
                    self.channels_list, self.feature_hw_list, strict=True
                )
            ]
            with torch.no_grad():
                _ = self.head(dry_run_features, *self.encoded_input_hw(*self.dry_run_input_hw))
        else:
            raise ValueError(
                "Unknown head_type: "
                f"{head_type!r}. Choose from: linear, conv_block, fpn, dpt, patch_linear, upernet, unet"
            )
        if sweep_heads and head_type != "patch_linear":
            raise ValueError(f"sweep_heads requires the patch_linear head, got {head_type!r}.")
        self._attach_neck(neck, head_type, neck_norm)
        self._attach_head_dropout(head_dropout, head_type)
        self._anyup = None
        self._attach_upsampler(upsampler, head_type)
        self.standardizer: FeatureStandardizer | None = None
        if feature_standardize:
            if not self.freeze_backbone:
                raise ValueError("feature_standardize requires a frozen backbone.")
            self.standardizer = FeatureStandardizer(self.channels_list).to(self._backbone_device())
            self.head = StandardizedHead(self.standardizer, self.head)

    @classmethod
    def from_config(
        cls, backbone: nn.Module, num_classes: int, config: SegmentationConfig, *, amp: bool
    ) -> Self:
        """Build the probe ``config`` describes; LoRA adapters must already be applied."""
        return cls(
            backbone=backbone,
            layer_names=list(config.layers),
            num_classes=num_classes,
            head_type=config.head,
            neck=config.neck,
            neck_norm=config.neck_norm,
            upsampler=config.upsampler,
            head_dropout=config.head_dropout,
            freeze_backbone=config.adaptation is Adaptation.FROZEN,
            temporal_pool=config.temporal_pool,
            sweep_heads=len(config.sweep_grid),
            feature_standardize=config.feature_standardize,
            amp=amp,
            backbone_batch_size=config.backbone_batch_size,
        )

    @property
    def sweep_head(self) -> SweepPatchLinearHead | None:
        """Return the ``SweepPatchLinearHead``, if the probe trains a sweep."""
        head = self.head.head if isinstance(self.head, StandardizedHead) else self.head
        return head if isinstance(head, SweepPatchLinearHead) else None

    def _require_standardizer(self) -> FeatureStandardizer:
        if self.standardizer is None:
            raise RuntimeError("This probe was built without feature_standardize.")
        return self.standardizer

    @torch.no_grad()
    def fit_standardizer(
        self,
        train: "CachedFeaturesDataset | BatchLoader",
        chunk_size: int = 256,
    ) -> None:
        """Fit the feature standardizer on every position of the training split.

        ``train`` is either the cached training features or the training loader; a loader costs
        one extra backbone pass. Both feed the same exact float64 moment accumulation.
        Samples with non-finite features are left out, like non-finite training batches; more
        than ``MAX_NONFINITE_FRACTION`` of them raises :class:`NonFiniteFeaturesError`.
        """
        standardizer = self._require_standardizer()
        sums: list[torch.Tensor] = []
        sq_sums: list[torch.Tensor] = []
        counts: list[int] = []
        samples = dropped = 0
        for chunk in self._standardizer_features(train, chunk_size):
            finite = _finite_samples(chunk)
            samples += len(finite)
            features = chunk
            if not bool(finite.all()):
                dropped += int((~finite).sum())
                features = [layer[finite] for layer in chunk]
            if not sums:
                sums = [
                    torch.zeros(f.shape[1], dtype=torch.float64, device=float64_device(f.device))
                    for f in features
                ]
                sq_sums = [torch.zeros_like(total) for total in sums]
                counts = [0] * len(features)
            for index, layer in enumerate(features):
                total, sq_total, count = feature_moments(layer)
                sums[index] += total
                sq_sums[index] += sq_total
                counts[index] += count
        if dropped:
            logger.warning(
                "Feature standardization left out %d of %d samples with non-finite features.",
                dropped,
                samples,
            )
            if dropped > MAX_NONFINITE_FRACTION * samples:
                raise NonFiniteFeaturesError(
                    f"Feature standardization left out {dropped} of {samples} samples with "
                    f"non-finite backbone features (limit {MAX_NONFINITE_FRACTION:.0%}). "
                    f"{FLOAT32_HINT}"
                )
        if not sums:
            raise ValueError("Feature standardization needs a non-empty training split.")
        standardizer.set_moments(sums, sq_sums, counts)
        logger.info("Feature standardization fit on %d training positions.", counts[0])

    def _standardizer_features(
        self, train: "CachedFeaturesDataset | BatchLoader", chunk_size: int
    ) -> Iterator[list[torch.Tensor]]:
        """Yield per-layer training features from the cache in chunks, or from the backbone."""
        device = self._backbone_device()
        if isinstance(train, CachedFeaturesDataset):
            for start in range(0, len(train), chunk_size):
                yield [
                    layer[start : start + chunk_size].to(device) for layer in train.layer_tensors
                ]
            return
        was_training = self.backbone.training
        try:
            for batch in train:
                images = (batch["image"] if isinstance(batch, dict) else batch[0]).to(device)
                yield self._backbone_features(
                    images, batch.get("doy") if isinstance(batch, dict) else None
                )
        finally:
            self.backbone.train(was_training)

    def _backbone_features(
        self, x: torch.Tensor, doy: torch.Tensor | None = None
    ) -> list[torch.Tensor]:
        """Run the backbone on images or a time series and return the hooked feature maps."""
        x, steps = self._flatten_time(x)
        self._features.clear()
        self._run_backbone(x, doy)
        return list(self._hooked_features(steps))

    def _flatten_time(self, x: torch.Tensor) -> tuple[torch.Tensor, int]:
        """Fold a ``(B, T, C, H, W)`` series into ``(B*T, C, H, W)`` images and return ``T``.

        Images pass through with zero time steps.
        """
        if x.ndim != 5:
            return x, 0
        if getattr(self.backbone, "snapshot_only", False):
            raise ValueError("This backbone supports snapshots only; drop input.time_steps.")
        return x.flatten(0, 1), x.shape[1]

    def _hooked_features(self, steps: int) -> Iterator[torch.Tensor]:
        """Yield each hooked layer's ``(B, C, H, W)`` map from the last backbone pass.

        The map is pooled over ``steps`` dates when nonzero.
        """
        for name in self.layer_names:
            feat = self._process_feature(self._features[name])
            yield self._pool_time(feat, steps) if steps else feat

    def _run_backbone(self, x: torch.Tensor, doy: torch.Tensor | None = None) -> None:
        """Run the backbone to fill the hooks; a frozen one runs under CUDA autocast if ``amp``."""
        if self.freeze_backbone:
            self.backbone.eval()
            use_amp = self.amp and x.device.type == "cuda"
            with torch.no_grad(), torch.autocast(device_type=x.device.type, enabled=use_amp):
                self._forward_frozen(x, doy)
        else:
            _ = forward_model_batch(self.backbone, x, doy=doy)

    def _forward_frozen(self, x: torch.Tensor, doy: torch.Tensor | None) -> None:
        """Fill the hooks from a frozen backbone, in sub-batches of ``backbone_batch_size``.

        The sub-batches' hooked features are concatenated, so the head still sees the whole batch.
        Dates that do not align with the (time-flattened) images run as one batch.
        """
        size = self.backbone_batch_size
        aligned = doy is None or doy.shape[0] == x.shape[0]
        if size is None or x.shape[0] <= size or not aligned:
            _ = forward_model_batch(self.backbone, x, doy=doy)
            return
        chunks: dict[str, list[torch.Tensor]] = {name: [] for name in self.layer_names}
        for start in range(0, x.shape[0], size):
            self._features.clear()
            part = None if doy is None else doy[start : start + size]
            _ = forward_model_batch(self.backbone, x[start : start + size], doy=part)
            for name in self.layer_names:
                chunks[name].append(self._features[name])
        self._features.update({name: torch.cat(parts) for name, parts in chunks.items()})

    def _upernet_decoder(self) -> nn.Module:
        upernet = self.head.head if isinstance(self.head, NeckedHead) else self.head
        return cast(nn.Module, upernet.decoder)

    def _attach_head_dropout(self, head_dropout: float, head_type: str) -> None:
        """Put channel dropout before the UPerNet classifier when requested."""
        if not head_dropout:
            return
        if head_type != "upernet":
            raise ValueError(f"head_dropout requires the upernet head, got {head_type!r}.")
        decoder = self._upernet_decoder()
        classifier = cast(nn.Module, decoder.classifier)
        decoder.classifier = nn.Sequential(nn.Dropout2d(head_dropout), classifier)

    def _attach_upsampler(self, upsampler: str, head_type: str) -> None:
        """Wrap the UPerNet classifier (after any head dropout) with frozen AnyUp when requested."""
        if upsampler == "none":
            return
        if upsampler != "anyup":
            raise ValueError(f"Unknown upsampler: {upsampler!r}. Choose from: none, anyup")
        if head_type != "upernet":
            raise ValueError(f"upsampler 'anyup' requires the upernet head, got {head_type!r}.")
        decoder = self._upernet_decoder()
        self._anyup = anyup.AnyUpClassifier(
            decoder.get_submodule("classifier"), anyup.load_anyup().to(self._backbone_device())
        )
        decoder.classifier = self._anyup
        self._anyup_rgb = anyup.rgb_guidance_indices(list(getattr(self.backbone, "bands", [])))
        logger.info("AnyUp before the classifier, guidance channels %s", self._anyup_rgb)

    def _attach_neck(self, neck: str, head_type: str, neck_norm: str = "layernorm") -> None:
        """Put the requested neck before the head after checking the hooked feature maps."""
        if neck == "none":
            if head_type == "unet" and len(set(self.feature_hw_list)) == 1:
                raise ValueError(
                    "head 'unet' needs a feature pyramid; the hooked layers share one resolution "
                    f"{self.feature_hw_list[0]}. Use neck 'vit' for ViT blocks."
                )
            return
        if neck not in ("vit", "vit_fine"):
            raise ValueError(f"Unknown neck: {neck!r}. Choose from: none, vit, vit_fine")
        if head_type not in NECK_HEADS:
            raise ValueError(
                f"neck {neck!r} requires head in {sorted(NECK_HEADS)}, got {head_type!r}."
            )
        trunk_hw = self.feature_hw_list[:3] if neck == "vit_fine" else self.feature_hw_list
        single = neck == "vit" and len(self.layer_names) == 1
        if not single and (len(self.layer_names) != 4 or len(set(trunk_hw)) != 1):
            raise ValueError(
                f"neck {neck!r} needs exactly 4 layers sharing one resolution (ViT blocks; with "
                f"'vit_fine' only the first three must; 'vit' also takes a single layer); got "
                f"{len(self.layer_names)} layers with sizes {self.feature_hw_list}. Pyramid "
                "backbones already provide multi-scale features."
            )
        self.head = NeckedHead(
            ViTNeck(self.channels_list, input_norm=neck_norm, native_finest=neck == "vit_fine"),
            self.head,
        )

    def register_hooks(self) -> None:
        """Register feature hooks and reject missing or duplicate layer names."""
        duplicate_layers = {name for name in self.layer_names if self.layer_names.count(name) > 1}
        if duplicate_layers:
            raise ValueError(
                f"Segmentation probe layers must be unique; duplicates: {sorted(duplicate_layers)}."
            )

        residual_branches = getattr(self.backbone, "residual_branch_layers", None)
        found_layers = set()
        for name, module in self.backbone.named_modules():
            if name.startswith("backbone."):
                name = name.replace("backbone.", "", 1)
            if name in self.layer_names:
                residual = bool(residual_branches and re.fullmatch(residual_branches, name))
                hook = self._hook_fn(name, residual_branch=residual)
                self.hooks.append(module.register_forward_hook(hook))
                found_layers.add(name)

        missing_layers = set(self.layer_names) - found_layers
        if missing_layers:
            available = [
                name.replace("backbone.", "", 1) if name.startswith("backbone.") else name
                for name, _ in self.backbone.named_modules()
            ]
            raise ValueError(
                f"Segmentation layers not found in backbone: {sorted(missing_layers)}. "
                f"Set segmentation.layers for this model to names it exposes, e.g. "
                f"{[n for n in available if n][:8]}."
            )

    def _hook_fn(
        self, name: str, *, residual_branch: bool = False
    ) -> Callable[[nn.Module, tuple[Any, ...], Any], None]:
        """Return a forward hook that captures the output of the named layer.

        A residual branch returns only its update, so its input is added to give the stream.
        """

        def hook(module: nn.Module, inputs: tuple[Any, ...], output: Any) -> None:  # noqa: ARG001
            self._features[name] = output + inputs[0] if residual_branch else output

        return hook

    def _backbone_device(self) -> torch.device:
        """Use a backbone parameter or buffer's device, defaulting to CPU."""
        p = next(self.backbone.parameters(), None)
        if p is not None:
            return p.device
        b = next(self.backbone.buffers(), None)
        if b is not None:
            return b.device
        return torch.device("cpu")

    def _dry_run_channels(self) -> list[int]:
        device = self._backbone_device()
        in_channels = int(getattr(self.backbone, "num_channels", 3))
        # Backbones built for one fixed input size declare it; everything else accepts 224.
        side = int(getattr(self.backbone, "probe_input_size", None) or 224)
        dummy = torch.randn(1, in_channels, side, side, device=device)
        self.dry_run_input_hw = (side, side)
        if not self.layer_names:
            self.layer_names = ["backbone_output"]
            self.hooks.append(self.backbone.register_forward_hook(self._hook_fn("backbone_output")))

        was_training = self.backbone.training
        self.backbone.eval()
        self._features.clear()
        with torch.no_grad():
            self.backbone(dummy)

        channels = []
        self.feature_hw_list: list[tuple[int, int]] = []
        for feat in self._hooked_features(0):
            channels.append(feat.shape[1])
            self.feature_hw_list.append((feat.shape[-2], feat.shape[-1]))
        self.backbone.train(was_training)
        return channels

    def _process_feature(self, feat: torch.Tensor) -> torch.Tensor:
        if feat.ndim == 2:
            return feat.view(feat.shape[0], feat.shape[1], 1, 1)
        if feat.ndim == 3:
            return self.reshape_tokens(feat)
        # Backbones that declare their 4D layout skip the shape guess, which fails once the grid
        # is at least as wide as the channels (Swin stage 0 at 512). Undeclared backbones are
        # read as NHWC when H == W and channels exceed the spatial dimensions, else NCHW.
        if feat.ndim == 4:
            layout = getattr(self.backbone, "feature_layout", None)
            if layout == "nhwc":
                return feat.permute(0, 3, 1, 2).contiguous()
            if layout == "nchw":
                return feat
            _, d1, d2, d3 = feat.shape
            if d1 == d2 and d3 > d1:
                return feat.permute(0, 3, 1, 2).contiguous()
        return feat

    def reshape_tokens(self, feat: torch.Tensor) -> torch.Tensor:
        """Reshape token features into a spatial grid, accounting for prefix tokens.

        A backbone that declares ``tokens_to_grid`` maps its own token layout instead.
        """
        to_grid: Callable[[torch.Tensor], torch.Tensor] | None = getattr(
            self.backbone, "tokens_to_grid", None
        )
        if to_grid is not None:
            return to_grid(feat)
        bsz, d1, d2 = feat.shape
        n_prefix = _resolve_num_prefix_tokens(self.backbone)

        # Try the declared prefix count before the 0/1-token fallbacks.
        for drop in dict.fromkeys(([n_prefix] if n_prefix is not None else []) + [0, 1]):
            if drop >= d1:
                continue
            side = math.isqrt(d1 - drop)
            if side * side == d1 - drop:
                return feat[:, drop:, :].permute(0, 2, 1).reshape(bsz, d2, side, side)

        # A declared prefix count fixes the token axis; never reinterpret channel width.
        # Otherwise, a square channel width can be mistaken for the patch grid.
        if n_prefix is None and d1 < d2:
            side = math.isqrt(d2)
            if side * side == d2:
                return feat.reshape(bsz, d1, side, side)
            side_no_cls = math.isqrt(d2 - 1) if d2 > 1 else 0
            if side_no_cls * side_no_cls == d2 - 1:
                return feat[:, :, 1:].reshape(bsz, d1, side_no_cls, side_no_cls)

        raise ValueError(
            "Could not reshape 3D feature map to 2D grid. "
            f"Got shape={tuple(feat.shape)}, num_prefix_tokens={n_prefix}. "
            "Expected tokens with L=s^2 after dropping prefix tokens."
        )

    @torch.no_grad()
    def extract_segmentation_features(
        self,
        dataloader: "BatchLoader",
        cache_dtype: torch.dtype = torch.float16,
    ) -> "CachedFeaturesDataset":
        """Run the frozen backbone once over *dataloader* and cache features.

        Args:
            dataloader: DataLoader that yields ``dict`` or ``(image, mask)`` batches.
            cache_dtype: Storage dtype for cached feature tensors. Use
                ``torch.float16`` (default) to halve RAM, or ``torch.float32``
                for full precision.

        Returns:
            A :class:`CachedFeaturesDataset` with one entry per sample, pooling
            temporal features across dates as in :meth:`forward`.
        """
        was_training = self.backbone.training
        self.backbone.eval()
        try:
            batches_per_layer: list[list[torch.Tensor]] = [[] for _ in self.layer_names]
            all_masks: list[torch.Tensor] = []
            device = self._backbone_device()

            for batch in dataloader:
                if isinstance(batch, dict):
                    images = batch["image"].to(device)
                    masks = batch["mask"]
                else:
                    images, masks = batch[0].to(device), batch[1]

                images, steps = self._flatten_time(images)

                if masks.ndim == 4:
                    masks = masks.squeeze(1)
                masks = masks.long()
                self._features.clear()
                # Not _run_backbone: cached features are extracted in float32, without autocast.
                self._forward_frozen(images, batch.get("doy") if isinstance(batch, dict) else None)

                for li, feat in enumerate(self._hooked_features(steps)):
                    batches_per_layer[li].append(feat.to(dtype=cache_dtype, device="cpu"))
                all_masks.append(masks.cpu())
        finally:
            self.backbone.train(was_training)

        layer_tensors = [torch.cat(batches) for batches in batches_per_layer]
        masks_tensor = torch.cat(all_masks)
        logger.info("Cached features for %s samples.", masks_tensor.shape[0])
        return CachedFeaturesDataset(layer_tensors, masks_tensor)

    def encoded_input_hw(self, input_h: int, input_w: int) -> tuple[int, int]:
        """Return the backbone's encoded canvas; plain modules cover the input."""
        encoded = getattr(self.backbone, "encoded_input_hw", None)
        return (input_h, input_w) if encoded is None else encoded(input_h, input_w)

    def decode_features(
        self, features: list[torch.Tensor], input_h: int, input_w: int
    ) -> torch.Tensor:
        """Decode on the encoded canvas, then crop or pad the logits to ``(input_h, input_w)``."""
        logits = self.head(features, *self.encoded_input_hw(input_h, input_w))
        return crop_or_pad(logits, input_h, input_w)

    @override
    def forward(self, x: torch.Tensor, *, doy: torch.Tensor | None = None) -> torch.Tensor:
        """Compute segmentation logits from input images.

        Args:
            x: ``(B, C, H, W)`` images or a ``(B, T, C, H, W)`` time series.
                Each time step is encoded as an image before pooling features over ``T``.
                This gives the head one map per sample.
            doy: Optional image-aligned ordinal dates for date-aware backbones.

        Returns:
            Logits tensor of shape ``(B, num_classes, H, W)``.
        """
        input_h, input_w = x.shape[-2:]
        x, steps = self._flatten_time(x)

        self._run_backbone(x, doy)

        features = list(self._hooked_features(steps))
        if (
            not self.freeze_backbone
            and torch.is_grad_enabled()
            and not any(f.requires_grad for f in features)
        ):
            raise RuntimeError(
                f"{type(self.backbone).__name__} returned features with no gradient, so LoRA or "
                "full fine-tuning would leave its weights unchanged. Remove torch.no_grad() or "
                "torch.inference_mode() from the model's forward pass."
            )
        check_finite_features(features)
        if self._anyup is not None:
            if steps:
                raise ValueError("upsampler 'anyup' does not support time series inputs.")
            guidance = anyup.anyup_guidance(x, self._anyup_rgb)
            self._anyup.guidance = crop_or_pad(guidance, *self.encoded_input_hw(input_h, input_w))
            try:
                return self.decode_features(features, input_h, input_w)
            finally:
                self._anyup.guidance = None
        return self.decode_features(features, input_h, input_w)

    def _pool_time(self, feat: torch.Tensor, steps: int) -> torch.Tensor:
        """Reduce ``(B*T, C, H, W)`` back to ``(B, C, H, W)`` over time."""
        c, h, w = feat.shape[1:]
        feat = feat.view(-1, steps, c, h, w)
        return feat.mean(dim=1) if self.temporal_pool == "mean" else feat.amax(dim=1)
