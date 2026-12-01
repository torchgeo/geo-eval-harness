"""SkySense HR Swin Transformer V2-Huge RGB encoder (Guo et al., CVPR 2024)."""

from pathlib import Path
from typing import Any, override

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.layers import PatchEmbed
from timm.models.swin_transformer_v2 import (
    PatchMerging,
    SwinTransformerV2Block,
    window_partition,
    window_reverse,
)
from torchvision.transforms import functional as TF

from geo_eval_harness.bands import BandCompatibilityError, BandSpec
from geo_eval_harness.hub import fetch_pinned_file, load_checksums

from ._band_mapping import resolve_src_indices
from ._input_units import detect_input_unit, to_rgb_display_scale
from ._normalization import NormalizationStrategy
from .interface import BenchModel

SKYSENSE_REPO = "BiliSakura/SkySense-transformers"
SKYSENSE_REVISION = "eb50219bbfcdf563f55a86ba9b0e2268dd151f04"
SKYSENSE_HR_WEIGHTS = "skysense-swinv2-huge-rgb/model.safetensors"

_RGB_BANDS = ("red", "green", "blue")
_IMAGENET_MEAN = list(IMAGENET_DEFAULT_MEAN)
_IMAGENET_STD = list(IMAGENET_DEFAULT_STD)
_SWIN_HUGE: dict[str, Any] = {
    "embed_dim": 352,
    "depths": (2, 2, 18, 2),
    "num_heads": (8, 16, 32, 64),
    "window_size": 8,
    "extra_norm_every": 6,
}


class _SkySenseBlock(SwinTransformerV2Block):
    """Swin V2 block with pad-before-shift windowing and optional trailing LayerNorm."""

    def __init__(
        self, dim: int, num_heads: int, window_size: int, *, shift: bool, extra_norm: bool
    ) -> None:
        super().__init__(
            dim,
            (window_size, window_size),
            num_heads,
            window_size=window_size,
            shift_size=window_size // 2 if shift else 0,
            always_partition=True,
            dynamic_mask=True,
            drop_path=0.0,
        )
        self.norm3 = nn.LayerNorm(dim) if extra_norm else None

    def _window_attn(self, x: torch.Tensor) -> torch.Tensor:
        _, height, width, channels = x.shape
        win_h, win_w = self.window_size
        pad_h, pad_w = (win_h - height % win_h) % win_h, (win_w - width % win_w) % win_w
        if pad_h or pad_w:
            x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
        _, padded_h, padded_w, _ = x.shape
        shift_h, shift_w = self.shift_size
        if shift_h or shift_w:
            x = torch.roll(x, shifts=(-shift_h, -shift_w), dims=(1, 2))
        windows = window_partition(x, self.window_size).view(-1, self.window_area, channels)
        attended = self.attn(windows, mask=self.get_attn_mask(x)).view(-1, win_h, win_w, channels)
        x = window_reverse(attended, self.window_size, (padded_h, padded_w))
        if shift_h or shift_w:
            x = torch.roll(x, shifts=(shift_h, shift_w), dims=(1, 2))
        return x[:, :height, :width, :].contiguous() if (pad_h or pad_w) else x

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run one post-norm Swin V2 block, followed by ``norm3`` when configured."""
        batch, height, width, channels = x.shape
        x = x + self.drop_path1(self.norm1(self._window_attn(x)))
        x = x.reshape(batch, -1, channels)
        x = x + self.drop_path2(self.norm2(self.mlp(x)))
        x = x.reshape(batch, height, width, channels)
        return x if self.norm3 is None else self.norm3(x)


class _SkySenseStage(nn.Module):
    """One Swin V2 stage with optional 2x patch merging."""

    def __init__(self, downsample: nn.Module, blocks: list[_SkySenseBlock]) -> None:
        super().__init__()
        self.downsample = downsample
        self.blocks = nn.Sequential(*blocks)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Downsample when configured, then run each block in sequence."""
        return self.blocks(self.downsample(x))


class _SkySenseSwinV2(nn.Module):
    """Swin Transformer V2 encoder matching SkySense HR's checkpoint layout."""

    def __init__(
        self,
        embed_dim: int,
        depths: tuple[int, ...],
        num_heads: tuple[int, ...],
        window_size: int,
        extra_norm_every: int,
    ) -> None:
        super().__init__()
        self.patch_embed = PatchEmbed(
            img_size=256,
            patch_size=4,
            in_chans=3,
            embed_dim=embed_dim,
            norm_layer=nn.LayerNorm,
            strict_img_size=False,
            output_fmt="NHWC",
        )
        dims = [embed_dim * (2**stage) for stage in range(len(depths))]
        self.layers = nn.Sequential(
            *(
                _SkySenseStage(
                    PatchMerging(dims[stage - 1], dims[stage]) if stage > 0 else nn.Identity(),
                    [
                        _SkySenseBlock(
                            dims[stage],
                            heads,
                            window_size,
                            shift=bool(idx % 2),
                            extra_norm=extra_norm_every > 0 and (idx + 1) % extra_norm_every == 0,
                        )
                        for idx in range(depth)
                    ],
                )
                for stage, (depth, heads) in enumerate(zip(depths, num_heads, strict=True))
            )
        )
        self.norm = nn.LayerNorm(dims[-1])

    @override
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return normalized final-stage NHWC features ``(B, H/32, W/32, C)``."""
        return self.norm(self.layers(self.patch_embed(images)))


def _remap_state_dict(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Map ``BiliSakura/SkySense-transformers`` Swin V2 keys to the timm stage layout."""
    return {
        (
            key.replace("norm3.", "norm.", 1)
            if key.startswith("norm3.")
            else key.replace("patch_embed.projection.", "patch_embed.proj.", 1)
            .replace("stages.", "layers.", 1)
            .replace(".attn.w_msa.", ".attn.")
            .replace(".ffn.layers.0.", ".mlp.fc1.")
            .replace(".ffn.layers.3.", ".mlp.fc2.")
        ): value
        for key, value in state.items()
        if not key.endswith((".relative_coords_table", ".relative_position_index"))
    }


class SkySenseHRBench(BenchModel):
    """SkySense high-resolution RGB Swin Transformer V2-Huge encoder.

    Loads the SHA-256-verified safetensors weights from ``BiliSakura/SkySense-transformers``
    directly into a native Swin V2 backbone without ``trust_remote_code``.

    Args:
        bands: Ordered :class:`BandSpec` list describing the dataset channels. Must include
            red, green, and blue.
        pretrained: Load the pinned, SHA-256-verified checkpoint.
        checkpoint_path: Local copy of ``model.safetensors`` to verify and load instead of
            downloading.
        normalization: Input-normalization strategy. ``model_native`` scales RGB inputs to
            display ``[0, 1]`` and applies ImageNet channel statistics.
    """

    feature_layout = "nhwc"

    def __init__(
        self,
        bands: list[BandSpec],
        *,
        pretrained: bool = True,
        checkpoint_path: str | Path | None = None,
        normalization: NormalizationStrategy | str = NormalizationStrategy.BANDSPEC_ZSCORE,
    ) -> None:
        source = resolve_src_indices(bands)
        if missing := [name for name in _RGB_BANDS if name not in source]:
            raise BandCompatibilityError(
                f"SkySense HR requires RGB bands {list(_RGB_BANDS)}; missing {missing}. "
                f"Available canonical bands: {sorted(source)}."
            )
        self.band_indices = [source[name] for name in _RGB_BANDS]
        self.handles_own_normalization = normalization == NormalizationStrategy.MODEL_NATIVE
        super().__init__(bands=bands, normalization=normalization)
        self._input_unit = (
            detect_input_unit([bands[i] for i in self.band_indices])
            if self.handles_own_normalization
            else None
        )
        self.backbone = _SkySenseSwinV2(**_SWIN_HUGE)
        if pretrained:
            digest = load_checksums("skysense.sha256")[SKYSENSE_HR_WEIGHTS]
            path = fetch_pinned_file(
                SKYSENSE_REPO,
                SKYSENSE_HR_WEIGHTS,
                SKYSENSE_REVISION,
                digest,
                local_path=checkpoint_path,
            )
            self.backbone.load_state_dict(
                _remap_state_dict(load_file(path, device="cpu")), strict=True
            )

    @override
    def normalize_inputs(self, images: torch.Tensor) -> torch.Tensor:
        """Select RGB channels in order and apply the configured normalization."""
        images = super().normalize_inputs(images)[:, self.band_indices]
        if self._input_unit is None:
            return images
        return TF.normalize(
            to_rgb_display_scale(images, self._input_unit), _IMAGENET_MEAN, _IMAGENET_STD
        )

    @override
    def _forward_patch_features(self, images: torch.Tensor) -> torch.Tensor:
        """Embed normalized RGB images ``(B, 3, H, W)`` into ``(B, C)`` via mean pooling."""
        return self.backbone(images).mean(dim=(1, 2))
