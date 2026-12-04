"""Embedding decoders registered in :data:`~geo_eval_harness.temporal.registry.DECODERS`.

Every decoder maps one ``(B, C, h, w)`` embedding map to ``(B, K, H, W)`` logits on the label grid.
Factories take ``in_channels``, ``num_outputs``, and ``widths``; only ``unet`` has hidden layers,
so the linear decoders accept ``widths`` to share the factory signature and do not use it.
"""

from collections.abc import Sequence
from typing import override

import torch
from torch import nn

from geo_eval_harness.models.segmentation_heads import PatchLinearHead, _resize_bilinear
from geo_eval_harness.temporal.registry import DECODERS, EmbeddingDecoder


def _double_conv(in_channels: int, out_channels: int, dropout: float) -> nn.Sequential:
    """Return two 3x3 conv + BatchNorm + ReLU layers followed by channel dropout."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Dropout2d(dropout),
    )


class UNetDecoder(EmbeddingDecoder):
    """Resample the embedding to the label grid, then apply a U-Net.

    The embedding is resampled bilinearly (``align_corners=False``) to ``output_size``. The U-Net
    has one level per entry of ``widths``: the first level runs at the label grid, each further
    level halves the resolution by 2x2 max pooling, and the last level is the bottleneck. The
    decoder path upsamples bilinearly to each skip's size, concatenates the skip, and applies a
    double convolution of the skip's width; a 1x1 convolution gives the logits.

    Args:
        in_channels: Embedding channels ``C``.
        num_outputs: Output channels ``K``.
        widths: Channel width of each level, finest first.
        dropout: ``Dropout2d`` probability after every double convolution.
    """

    def __init__(
        self, in_channels: int, num_outputs: int, widths: Sequence[int], dropout: float = 0.1
    ) -> None:
        super().__init__()
        widths = list(widths)
        if not widths or any(width <= 0 for width in widths):
            raise ValueError(f"unet widths must be a non-empty list of positive ints, got {widths}")
        self.encoder = nn.ModuleList(
            _double_conv(cin, cout, dropout)
            for cin, cout in zip([in_channels, *widths[:-1]], widths, strict=True)
        )
        self.decoder = nn.ModuleList(
            _double_conv(coarse + fine, fine, dropout)
            for coarse, fine in zip(widths[:0:-1], widths[-2::-1], strict=True)
        )
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.classifier = nn.Conv2d(widths[0], num_outputs, kernel_size=1)

    @override
    def forward(self, embedding: torch.Tensor, output_size: tuple[int, int]) -> torch.Tensor:
        """Return ``(B, K, *output_size)`` logits."""
        x = _resize_bilinear(embedding, output_size)
        skips: list[torch.Tensor] = []
        for index, level in enumerate(self.encoder):
            if index:
                x = self.pool(x)
            x = level(x)
            skips.append(x)
        for block, skip in zip(self.decoder, reversed(skips[:-1]), strict=True):
            x = block(
                torch.cat([_resize_bilinear(x, (skip.shape[-2], skip.shape[-1])), skip], dim=1)
            )
        return self.classifier(x)


class LinearDecoder(EmbeddingDecoder):
    """A 1x1 convolution followed by bilinear resampling to the label grid.

    A 1x1 convolution commutes with bilinear resampling (the interpolation weights sum to one), so
    this equals resampling the embedding first and is cheaper whenever ``K < C``.

    Args:
        in_channels: Embedding channels ``C``.
        num_outputs: Output channels ``K``.
    """

    def __init__(self, in_channels: int, num_outputs: int) -> None:
        super().__init__()
        self.classifier = nn.Conv2d(in_channels, num_outputs, kernel_size=1)

    @override
    def forward(self, embedding: torch.Tensor, output_size: tuple[int, int]) -> torch.Tensor:
        """Return ``(B, K, *output_size)`` logits."""
        return _resize_bilinear(self.classifier(embedding), output_size)


class PatchLinearDecoder(EmbeddingDecoder):
    """Project each token to an ``s x s`` pixel block with :class:`PatchLinearHead`.

    The block size ``s`` is the label grid divided by the token grid and must be square. The
    projection is created on the first forward pass, once ``s`` is known, so run one forward pass
    before collecting parameters for an optimizer.

    Args:
        in_channels: Embedding channels ``C``.
        num_outputs: Output channels ``K``.
    """

    def __init__(self, in_channels: int, num_outputs: int) -> None:
        super().__init__()
        self.head = PatchLinearHead([in_channels], num_outputs)

    @override
    def forward(self, embedding: torch.Tensor, output_size: tuple[int, int]) -> torch.Tensor:
        """Return ``(B, K, *output_size)`` logits."""
        return self.head([embedding], *output_size)


@DECODERS.register("unet")
def build_unet(*, in_channels: int, num_outputs: int, widths: Sequence[int]) -> UNetDecoder:
    """Return a :class:`UNetDecoder` with one level per entry of ``widths``."""
    return UNetDecoder(in_channels, num_outputs, widths)


@DECODERS.register("linear")
def build_linear(*, in_channels: int, num_outputs: int, widths: Sequence[int]) -> LinearDecoder:
    """Return a :class:`LinearDecoder`; ``widths`` is unused."""
    del widths
    return LinearDecoder(in_channels, num_outputs)


@DECODERS.register("patch_linear")
def build_patch_linear(
    *, in_channels: int, num_outputs: int, widths: Sequence[int]
) -> PatchLinearDecoder:
    """Return a :class:`PatchLinearDecoder`; ``widths`` is unused."""
    del widths
    return PatchLinearDecoder(in_channels, num_outputs)
