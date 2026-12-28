"""NanoGeoViT lightweight Vision Transformer encoder."""

from pathlib import Path
from typing import override

import torch
import torch.nn as nn
from safetensors.torch import load_file

from geo_eval_harness.bands import BandCompatibilityError, BandSpec
from geo_eval_harness.hub import fetch_pinned_file

from ._band_mapping import resolve_src_indices
from ._input_units import detect_input_unit, to_rgb_display_scale
from ._normalization import NormalizationStrategy
from .interface import BenchModel

_HF_REPO_ID = "shivakumarinduri/nanogeovit"
_HF_FILENAME = "model.safetensors"
_HF_REVISION = "90f361174ad5ec366d56e8f01734a0f4501e7011"
_HF_SHA256 = "a4915c1eee63b5f0ef2f986c70c6559822b28395e9b9575bca07f1714e8ba7f6"


class PatchEmbed(nn.Module):
    """Patchify 2D images with a strided convolution."""

    def __init__(self, img_size: int = 64, patch: int = 8, in_ch: int = 3, dim: int = 128) -> None:
        super().__init__()
        self.n = (img_size // patch) ** 2
        self.proj = nn.Conv2d(in_ch, dim, kernel_size=patch, stride=patch)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project input images into patch embeddings."""
        x = self.proj(x)
        return x.flatten(2).transpose(1, 2)


class TransformerBlock(nn.Module):
    """Pre-norm multi-head self-attention + MLP block."""

    def __init__(
        self, dim: int = 128, heads: int = 4, mlp_ratio: int = 4, drop: float = 0.1
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=drop, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(dim * mlp_ratio, dim),
            nn.Dropout(drop),
        )

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply pre-norm self-attention and MLP residual blocks."""
        h = self.norm1(x)
        a, _ = self.attn(h, h, h)
        x = x + a
        return x + self.mlp(self.norm2(x))


class NanoGeoViT(nn.Module):
    """6-layer Vision Transformer for 64x64 RGB satellite imagery."""

    def __init__(  # noqa: PLR0913 - architecture hyperparameters
        self,
        img_size: int = 64,
        patch: int = 8,
        in_ch: int = 3,
        dim: int = 128,
        depth: int = 6,
        heads: int = 4,
        mlp_ratio: int = 4,
        num_classes: int = 3,
        drop: float = 0.1,
    ) -> None:
        super().__init__()
        self.patch = PatchEmbed(img_size, patch, in_ch, dim)
        n_patches = (img_size // patch) ** 2
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, n_patches + 1, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)
        self.blocks = nn.ModuleList(
            [TransformerBlock(dim, heads, mlp_ratio, drop) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return the 128-d normalized [CLS] embedding."""
        x = self.patch(x)
        cls = self.cls.expand(x.size(0), -1, -1)
        x = torch.cat([cls, x], dim=1) + self.pos
        for block in self.blocks:
            x = block(x)
        return self.norm(x[:, 0])

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return 3-class LULC logits."""
        return self.head(self.forward_features(x))


class NanoGeoViTBench(BenchModel):
    """BenchModel wrapper for NanoGeoViT (1.22M params, 64x64 RGB)."""

    probe_input_size = 64
    band_order: tuple[str, ...] = ("red", "green", "blue")

    def __init__(
        self,
        bands: list[BandSpec],
        *,
        pretrained: bool = True,
        checkpoint_path: str | Path | None = None,
        normalization: NormalizationStrategy | str = NormalizationStrategy.MODEL_NATIVE,
    ) -> None:
        self.handles_own_normalization = (
            NormalizationStrategy(normalization) == NormalizationStrategy.MODEL_NATIVE
        )
        super().__init__(bands=bands, normalization=normalization)
        source = resolve_src_indices(bands, preferred_sensors=("s2",))
        missing = [name for name in self.band_order if name not in source]
        if missing:
            raise BandCompatibilityError(
                f"NanoGeoViT requires {missing}; available bands: {sorted(source)}."
            )
        self._indices = [source[name] for name in self.band_order]
        self._unit = (
            detect_input_unit([bands[i] for i in self._indices])
            if self.handles_own_normalization
            else None
        )
        self.backbone = NanoGeoViT()
        if pretrained:
            path = fetch_pinned_file(
                _HF_REPO_ID,
                _HF_FILENAME,
                revision=_HF_REVISION,
                sha256=_HF_SHA256,
                local_path=checkpoint_path,
            )
            self.backbone.load_state_dict(load_file(str(path)))
        self.backbone.eval()

    @override
    def _forward_patch_features(self, images: torch.Tensor) -> torch.Tensor:
        rgb = images[:, self._indices]
        if self._unit is not None:
            rgb = (to_rgb_display_scale(rgb, self._unit) - 0.5) / 0.5
        return self.backbone.forward_features(rgb)
