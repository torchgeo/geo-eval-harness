"""Head layers shared by image segmentation heads and temporal embedding decoders.

This module imports only PyTorch, so temporal decoders reuse the patch-linear head without
importing the model package with its backbones and ``transformers``.
"""

from typing import Protocol, override

import torch
import torch.nn as nn
import torch.nn.functional as F


class _PatchSized(Protocol):
    patch_size: int | None


def _resize_bilinear(x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Bilinearly resize ``(B, C, h, w)`` maps to *size*, returning *x* when it already matches."""
    if x.shape[-2:] == size:
        return x
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def _square_patch_size(head: _PatchSized, feat: torch.Tensor, input_h: int, input_w: int) -> int:
    """Return the square patch size that maps the token grid of ``feat`` onto the input.

    The size must match ``head.patch_size`` once the head's first forward pass has set it.
    """
    grid_h, grid_w = feat.shape[-2:]
    patch_h, patch_w = round(input_h / grid_h), round(input_w / grid_w)
    name = type(head).__name__
    if patch_h != patch_w:
        raise ValueError(
            f"{name} requires square patch geometry. "
            f"Got input=({input_h}, {input_w}) and grid=({grid_h}, {grid_w})."
        )
    if patch_h <= 0:
        raise ValueError(f"Patch size must be positive, got {patch_h}.")
    if head.patch_size is not None and head.patch_size != patch_h:
        raise ValueError(
            f"{name} was initialized for patch_size={head.patch_size}, "
            f"but got patch_size={patch_h}."
        )
    return patch_h


class PatchLinearHead(nn.Module):
    """ViT-specific patch decoder using a per-token linear projection.

    The first hooked feature map is interpreted as a token grid. Each token is
    independently projected from ``D`` channels to ``C * P^2`` logits via a
    1x1 conv, then rearranged to pixel space with ``pixel_shuffle(P)``.

    Args:
        channels_list: Channel count for each hooked feature layer. Only the
            first entry is used.
        num_classes: Number of segmentation output classes.
    """

    def __init__(self, channels_list: list[int], num_classes: int) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.in_channels = channels_list[0]
        self.norm = ChannelLayerNorm(self.in_channels)
        self.conv: nn.Conv2d | None = None
        self.patch_size: int | None = None

    def _ensure_conv(self, patch_size: int, device: torch.device) -> nn.Conv2d:
        if self.conv is None:
            conv = nn.Conv2d(self.in_channels, self.num_classes * patch_size**2, kernel_size=1)
            self.conv = conv.to(device=device, dtype=self.norm.norm.weight.dtype)
            self.patch_size = patch_size
        elif self.conv.weight.device != device:
            self.conv = self.conv.to(device)
        return self.conv

    @override
    def forward(self, features: list[torch.Tensor], input_h: int, input_w: int) -> torch.Tensor:
        """Project the token grid into pixel logits."""
        feat = features[0]
        patch_size = _square_patch_size(self, feat, input_h, input_w)
        conv = self._ensure_conv(patch_size, feat.device)
        logits = conv(self.norm(feat.to(conv.weight.dtype)))
        logits = F.pixel_shuffle(logits, patch_size)
        return _resize_bilinear(logits, (input_h, input_w))


class ChannelLayerNorm(nn.Module):
    """LayerNorm over the channel dimension of a (B, C, H, W) feature map.

    ViT features can have outliers and large scale differences between layers.
    Per-position channel normalization avoids sharing outliers through batch statistics.
    """

    def __init__(self, num_channels: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(num_channels)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply layer norm over channels."""
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()
