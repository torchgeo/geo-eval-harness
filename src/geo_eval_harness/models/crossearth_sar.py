"""CrossEarth-SAR physics-guided sparse MoE ViT encoders (Ye et al., arXiv:2603.12008).

Reimplements ``DinoMoEVisionTransformer_balance_sar`` and ``SAR_MoEFFN_balance`` from
https://github.com/VisionXLab/CrossEarth-SAR at commit ``6932827`` without ``mmseg`` or
``xformers``.
"""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import override

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.layers import Mlp, PatchEmbed
from timm.models.vision_transformer import Attention, LayerScale
from torchvision.transforms import functional as TF

from geo_eval_harness.bands import BandCompatibilityError, BandSpec
from geo_eval_harness.errors import UnsupportedNormalizationError
from geo_eval_harness.hub import fetch_pinned_file, load_checksums

from ._band_mapping import sar_polarization
from ._hub_helpers import group_by_sensor
from ._normalization import NormalizationStrategy
from ._pooling import VALID_MODES, pool_tokens
from .interface import BenchModel

CROSSEARTH_SAR_REPO = "isaaccorley/CrossEarth-SAR"
CROSSEARTH_SAR_REVISION = "0bad41e83a2795ab2bb51557b79068f71db7365c"

_PATCH_SIZE = 16
_NATIVE_SIZE = 512
_SAR_DESC_DIM = 3
_HIST_BINS = 8
_HIST_BOUND = 3.14
_IMAGENET_MEAN = list(IMAGENET_DEFAULT_MEAN)
_IMAGENET_STD = list(IMAGENET_DEFAULT_STD)

_SAR_SENSORS = ("s1", "sar", "s1_asc", "s1_desc")
_GRAYSCALE_SAR_SOURCES = frozenset({"sar", "gray"})
_POL_ORDER = {"vv": 0, "vh": 1, "hh": 2, "hv": 3}


@dataclass(frozen=True)
class _VariantSpec:
    filename: str
    embed_dim: int
    depth: int
    num_heads: int
    num_experts: int


# ViT-S and ViT-B CPT checkpoints use 6 experts; ViT-L uses 5 (all top-1).
_VARIANTS: dict[str, _VariantSpec] = {
    "vit_s": _VariantSpec("crossearthsar_vits.safetensors", 384, 12, 6, 6),
    "vit_b": _VariantSpec("crossearthsar_vitb.safetensors", 768, 12, 12, 6),
    "vit_l": _VariantSpec("crossearthsar_vitl.safetensors", 1024, 24, 16, 5),
}


def _pol_sort_key(band: BandSpec, index: int) -> tuple[int, int]:
    return (_POL_ORDER.get(sar_polarization(band), 99), index)


def _select_sar_bands(bands: list[BandSpec]) -> list[int]:
    """Select 1 to 3 SAR channels from ``bands``, rejecting non-SAR inputs."""
    by_sensor = group_by_sensor(bands)
    for sensor in _SAR_SENSORS:
        if sensor in by_sensor:
            indices = sorted(by_sensor[sensor], key=lambda i: _pol_sort_key(bands[i], i))
            if len(indices) > 3:
                names = [bands[i].name for i in indices]
                raise BandCompatibilityError(
                    f"CrossEarth-SAR accepts 1 to 3 SAR bands; got {len(indices)} ({names}). "
                    "Select a 1-3 band subset with --bands."
                )
            return indices

    if len(bands) == 3 and all(b.source_name.lower() in _GRAYSCALE_SAR_SOURCES for b in bands):
        return [0, 1, 2]

    available = [(b.sensor, b.name) for b in bands]
    raise BandCompatibilityError(
        f"CrossEarth-SAR requires SAR bands (sensors {list(_SAR_SENSORS)} or grayscale SAR); "
        f"got {available}."
    )


def _native_display_scale(selected: list[BandSpec]) -> float:
    """Return the divisor bringing 8-bit or [0, 1] SAR intensity to [0, 1]."""
    if any(b.unit is not None or b.min < 0.0 or b.max > 255.0 for b in selected):
        details = [(b.name, b.unit, b.min, b.max) for b in selected]
        raise UnsupportedNormalizationError(
            "CrossEarth-SAR model normalization expects 8-bit [0, 255] or [0, 1] SAR intensity; "
            f"got {details}. Use --normalization dataset."
        )
    return 255.0 if max(b.max for b in selected) > 1.0 else 1.0


def _to_three_channels(images: torch.Tensor) -> torch.Tensor:
    """Expand 1-band ``[x, x, x]`` or 2-band ``[vv, vh, (vv+vh)/2]`` SAR tensors to 3 channels."""
    channels = images.shape[1]
    if channels == 3:
        return images
    if channels == 1:
        return images.repeat(1, 3, 1, 1)
    return torch.cat((images, images.mean(dim=1, keepdim=True)), dim=1)


class _SARMoEFFN(nn.Module):
    """Physics-guided top-1 sparse Mixture-of-Experts FFN."""

    def __init__(self, dim: int, hidden_dim: int, num_experts: int) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.experts = nn.ModuleList([Mlp(dim, hidden_dim) for _ in range(num_experts)])
        self.router = nn.Linear(dim + _SAR_DESC_DIM, num_experts)

    @override
    def forward(self, x: torch.Tensor, sar_feat: torch.Tensor) -> torch.Tensor:
        """Route each token with concatenated image-level SAR descriptors to its top-1 expert."""
        batch, tokens, dim = x.shape
        router_in = torch.cat((x, sar_feat.unsqueeze(1).expand(-1, tokens, -1)), dim=-1)
        probs = self.router(router_in).softmax(dim=-1)
        gates, indices = probs.reshape(-1, self.num_experts).topk(1, dim=-1)
        x_flat = x.reshape(-1, dim)
        out = torch.zeros_like(x_flat)
        for expert_idx, expert in enumerate(self.experts):
            rows = (indices.squeeze(-1) == expert_idx).nonzero(as_tuple=True)[0]
            if rows.numel() == 0:
                continue
            out[rows] = expert(x_flat[rows]) * gates[rows]
        return out.view(batch, tokens, dim)


class _SARMoEBlock(nn.Module):
    """DINOv2 transformer block with LayerScale and physics-guided sparse MoE FFN."""

    def __init__(self, dim: int, num_heads: int, num_experts: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=True)
        self.ls1 = LayerScale(dim, init_values=1e-5)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = _SARMoEFFN(dim, dim * 4, num_experts=num_experts)
        self.ls2 = LayerScale(dim, init_values=1e-5)

    @override
    def forward(self, x: torch.Tensor, sar_feat: torch.Tensor) -> torch.Tensor:
        """Apply attention and MoE residual sublayers."""
        x = x + self.ls1(self.attn(self.norm1(x)))
        return x + self.ls2(self.mlp(self.norm2(x), sar_feat))


class _CrossEarthSAREncoder(nn.Module):
    """DINOv2 ViT backbone with physics-guided sparse MoE blocks."""

    num_prefix_tokens = 1

    def __init__(self, spec: _VariantSpec) -> None:
        super().__init__()
        self.patch_embed = PatchEmbed(
            img_size=_NATIVE_SIZE,
            patch_size=_PATCH_SIZE,
            in_chans=3,
            embed_dim=spec.embed_dim,
            strict_img_size=False,
        )
        num_patches = (_NATIVE_SIZE // _PATCH_SIZE) ** 2
        self.cls_token = nn.Parameter(torch.zeros(1, 1, spec.embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, spec.embed_dim))
        self.blocks = nn.ModuleList(
            [
                _SARMoEBlock(spec.embed_dim, spec.num_heads, spec.num_experts)
                for _ in range(spec.depth)
            ]
        )
        self.norm = nn.LayerNorm(spec.embed_dim, eps=1e-6)
        self.register_buffer(
            "_imagenet_mean",
            torch.tensor(_IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "_imagenet_std",
            torch.tensor(_IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        sobel = torch.tensor(
            [
                [[[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]],
                [[[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]],
            ]
        )
        self.register_buffer("_sobel", sobel, persistent=False)

    @torch.no_grad()
    def compute_sar_descriptor(self, images: torch.Tensor) -> torch.Tensor:
        """Compute per-image ``[orientation_entropy, ENL, local_roughness]`` descriptors."""
        mean = self.get_buffer("_imagenet_mean")
        std = self.get_buffer("_imagenet_std")
        denorm = (images.float() * std + mean).clamp(0.0, 1.0)
        log_i = torch.log1p(denorm.mean(dim=1, keepdim=True).abs())

        gx, gy = F.conv2d(log_i, self.get_buffer("_sobel"), padding=1).unbind(dim=1)
        angles = torch.atan2(gy, gx).flatten(1)
        in_range = (angles >= -_HIST_BOUND) & (angles <= _HIST_BOUND)
        bins = ((angles + _HIST_BOUND) * (_HIST_BINS / (2.0 * _HIST_BOUND))).long()
        bins = bins.clamp(0, _HIST_BINS - 1)
        # Per-sample histograms keep routing batch-size invariant while matching B=1 upstream.
        hist = torch.zeros(images.shape[0], _HIST_BINS, device=images.device, dtype=torch.float32)
        hist.scatter_add_(1, bins, in_range.to(torch.float32))
        probs = hist / (hist.sum(dim=1, keepdim=True) + 1e-6)
        orient_entropy = -(probs * torch.log(probs + 1e-6)).sum(dim=1, keepdim=True)

        enl = (log_i.mean(dim=(2, 3)) / (log_i.std(dim=(2, 3)) + 1e-6)) ** 2
        roughness = F.avg_pool2d(log_i, kernel_size=7, stride=7).var(dim=(2, 3))
        return torch.cat((orient_entropy, enl, roughness), dim=1).to(images.dtype)

    def _interpolate_pos_embed(self, height: int, width: int, dtype: torch.dtype) -> torch.Tensor:
        grid_h, grid_w = height // _PATCH_SIZE, width // _PATCH_SIZE
        base_grid = math.isqrt(self.pos_embed.shape[1] - 1)
        if grid_h == base_grid and grid_w == base_grid:
            return self.pos_embed.to(dtype)
        pos = self.pos_embed.float()
        patch_pos = pos[:, 1:].reshape(1, base_grid, base_grid, -1).permute(0, 3, 1, 2)
        patch_pos = F.interpolate(
            patch_pos,
            scale_factor=((grid_h + 0.1) / base_grid, (grid_w + 0.1) / base_grid),
            mode="bicubic",
            align_corners=False,
        )
        return torch.cat((pos[:, :1], patch_pos.permute(0, 2, 3, 1).flatten(1, 2)), dim=1).to(dtype)

    def forward_features(self, images: torch.Tensor) -> torch.Tensor:
        """Encode ``(B, 3, H, W)`` SAR images into normed ``(B, 1 + N, D)`` tokens."""
        batch, _, height, width = images.shape
        if (
            height < _PATCH_SIZE
            or width < _PATCH_SIZE
            or height % _PATCH_SIZE
            or width % _PATCH_SIZE
        ):
            raise ValueError(
                f"CrossEarth-SAR input height and width must be positive multiples of "
                f"{_PATCH_SIZE}; got {(height, width)}."
            )
        sar_feat = self.compute_sar_descriptor(images)
        tokens = self.patch_embed(images)
        x = torch.cat((self.cls_token.expand(batch, -1, -1), tokens), dim=1)
        x = x + self._interpolate_pos_embed(height, width, x.dtype)
        for block in self.blocks:
            x = block(x, sar_feat)
        return self.norm(x)


class CrossEarthSARBench(BenchModel):
    """CrossEarth-SAR physics-guided sparse MoE ViT encoder.

    Downloads pinned, SHA-256-verified backbone-only safetensors weights from
    ``isaaccorley/CrossEarth-SAR`` (extracted from ``conquer997/CrossEarth-SAR``).

    Args:
        bands: Ordered :class:`BandSpec` list describing the dataset channels. Must provide
            1 to 3 SAR bands (sensors ``s1``, ``sar``, ``s1_asc``, ``s1_desc``) or 3-channel
            grayscale SAR.
        variant: Model size — ``"vit_s"`` (6 experts), ``"vit_b"`` (6 experts), or ``"vit_l"``
            (5 experts).
        pretrained: Load the pinned, SHA-256-verified checkpoint.
        checkpoint_path: Local copy of the safetensors checkpoint to verify and load instead of
            downloading.
        pool: Token pooling mode (``"mean"``, ``"cls"``, or ``"both"``).
        normalization: Input-normalization strategy. ``model_native`` scales 8-bit or [0, 1]
            SAR intensity to [0, 1] and applies ImageNet channel statistics.
    """

    def __init__(  # noqa: PLR0913 - benchmark constructor options
        self,
        bands: list[BandSpec],
        *,
        variant: str = "vit_l",
        pretrained: bool = True,
        checkpoint_path: str | Path | None = None,
        pool: str = "mean",
        normalization: NormalizationStrategy | str = NormalizationStrategy.BANDSPEC_ZSCORE,
    ) -> None:
        if variant not in _VARIANTS:
            raise ValueError(
                f"Unknown CrossEarth-SAR variant {variant!r}; choose from {sorted(_VARIANTS)}."
            )
        if pool not in VALID_MODES:
            raise ValueError(f"pool must be one of {VALID_MODES}, got {pool!r}.")
        self.band_indices = _select_sar_bands(bands)
        self.handles_own_normalization = normalization == NormalizationStrategy.MODEL_NATIVE
        super().__init__(bands=bands, normalization=normalization)
        self.variant = variant
        self.pool = pool
        self._display_scale = (
            _native_display_scale([bands[i] for i in self.band_indices])
            if self.handles_own_normalization
            else None
        )
        self._last_grid_hw: tuple[int, int] = (
            _NATIVE_SIZE // _PATCH_SIZE,
            _NATIVE_SIZE // _PATCH_SIZE,
        )

        spec = _VARIANTS[variant]
        self.backbone = _CrossEarthSAREncoder(spec)
        if pretrained:
            digest = load_checksums("crossearth_sar.sha256")[spec.filename]
            path = fetch_pinned_file(
                CROSSEARTH_SAR_REPO,
                spec.filename,
                CROSSEARTH_SAR_REVISION,
                digest,
                local_path=checkpoint_path,
            )
            self.backbone.load_state_dict(load_file(path, device="cpu"), strict=True)

    @override
    def normalize_inputs(self, images: torch.Tensor) -> torch.Tensor:
        """Select SAR channels, apply the configured normalization, and expand to 3 channels."""
        images = super().normalize_inputs(images)[:, self.band_indices]
        if self._display_scale is not None:
            images = _to_three_channels(images / self._display_scale)
            return TF.normalize(images, _IMAGENET_MEAN, _IMAGENET_STD)
        return _to_three_channels(images)

    def tokens_to_grid(self, tokens: torch.Tensor) -> torch.Tensor:
        """Reshape hooked ``(B, 1 + H*W, D)`` tokens into ``(B, D, H, W)`` feature maps."""
        height, width = self._last_grid_hw
        return (
            tokens[:, 1:].permute(0, 2, 1).reshape(tokens.shape[0], -1, height, width).contiguous()
        )

    @override
    def _forward_patch_features(self, images: torch.Tensor) -> torch.Tensor:
        """Embed normalized 3-channel SAR images ``(B, 3, H, W)`` into ``(B, K)`` vectors."""
        self._last_grid_hw = (images.shape[-2] // _PATCH_SIZE, images.shape[-1] // _PATCH_SIZE)
        tokens = self.backbone.forward_features(images)
        return pool_tokens(tokens, self.pool, num_prefix_tokens=1)
