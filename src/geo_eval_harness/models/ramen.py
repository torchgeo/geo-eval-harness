"""RAMEN ViT-B encoder (Houdré et al., CVPR 2026; arXiv:2512.05025).

Reimplements ``RAMEN_Encoder_MonoTemporal`` from https://github.com/nicolashoudre/RAMEN at commit
``ca52286`` (MIT), since upstream ships the encoder inside a PANGAEA fork rather than a library.
"""

import math
from pathlib import Path
from typing import override

import torch
import torch.nn.functional as F
from timm.models.vision_transformer import Block
from torch import nn
from torchgeo.models.scale_mae import (
    get_1d_sincos_pos_embed_from_grid_torch,
    get_2d_sincos_pos_embed_with_resolution,
)

from geo_eval_harness.bands import BandCompatibilityError, BandSpec
from geo_eval_harness.hub import fetch_pinned_file, load_checksums

from ._band_mapping import (
    ELEVATION_SENSORS,
    S2_WAVELENGTHS_UM,
    canonical_band_name,
    sar_polarization,
)
from ._hub_helpers import group_by_sensor
from ._image_size import require_square_tiles
from ._normalization import NormalizationStrategy
from .interface import BenchModel

_CHECKPOINT = (
    "nicolashoudre/RAMEN",
    "ramen_base_99.ckpt",
    "363e00cd903799aee560c38015eed9f2582f2752",
)
_ARCH: dict[str, int] = {"embed_dim": 768, "depth": 12, "num_heads": 12}
_UNUSED_PREFIXES = ("ltae.", "dem_projector.")
# RAMEN's MMEarth pretraining config puts Sentinel-2 cirrus at 1370 nm instead of ESA's 1375 nm.
_S2_WAVELENGTHS_NM: dict[str, float] = {
    **{name: wl * 1000.0 for name, wl in S2_WAVELENGTHS_UM.items()},
    "cirrus": 1370.0,
}
# Untagged Sentinel-1 maps to ascending vectors, matching upstream's PANGAEA config.
_SAR_ORBITS = {"s1": "asc", "sar": "asc", "s1_asc": "asc", "s1_desc": "des"}
_POLARIZATIONS = ("vv", "vh", "hv", "hh")


def _sar_channel(band: BandSpec) -> str:
    name = sar_polarization(band)
    if name not in _POLARIZATIONS:
        raise BandCompatibilityError(
            f"RAMEN radar takes VV, VH, HV, or HH backscatter; got {band.name!r} ({band.sensor!r})."
        )
    if band.unit != "db":
        raise BandCompatibilityError(
            f"RAMEN expects Sentinel-1 backscatter in dB; {band.name!r} has unit {band.unit!r}."
        )
    return f"{_SAR_ORBITS[band.sensor.lower()]}_{name}"


def _optical_channel(band: BandSpec) -> float:
    sensor = band.sensor.lower()
    if sensor in ELEVATION_SENSORS:
        raise BandCompatibilityError(f"RAMEN has no mapping for {sensor!r} band {band.name!r}.")
    if sensor == "s2":
        name = canonical_band_name(band.name)
        if name not in _S2_WAVELENGTHS_NM:
            raise BandCompatibilityError(f"RAMEN has no Sentinel-2 wavelength for {band.name!r}.")
        return _S2_WAVELENGTHS_NM[name]
    if band.wavelength_um is None:
        raise BandCompatibilityError(
            f"RAMEN needs a center wavelength for {band.name!r} ({band.sensor!r})."
        )
    return band.wavelength_um * 1000.0


def _route_bands(
    bands: list[BandSpec],
) -> list[tuple[list[int], tuple[float, ...] | tuple[str, ...]]]:
    """Group input channels by sensor into ``(indices, channel_keys)`` modalities."""
    modalities: list[tuple[list[int], tuple[float, ...] | tuple[str, ...]]] = []
    for sensor, indices in group_by_sensor(bands).items():
        channels: tuple[float, ...] | tuple[str, ...] = (
            tuple(_sar_channel(bands[i]) for i in indices)
            if sensor in _SAR_ORBITS
            else tuple(_optical_channel(bands[i]) for i in indices)
        )
        if len(set(channels)) != len(channels):
            raise BandCompatibilityError(f"Duplicate RAMEN channel mapping: {channels}.")
        modalities.append((indices, channels))
    return modalities


def _projection_mlp(dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim), nn.LayerNorm(dim)
    )


class _SpectralProjector(nn.Module):
    """Map center wavelengths in nm to ``(C, D)`` channel embeddings."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.mlp = _projection_mlp(dim)

    @override
    def forward(self, wavelengths_nm: torch.Tensor) -> torch.Tensor:
        """Encode ``(C,)`` wavelengths into ``(C, D)`` embeddings."""
        return self.mlp(get_1d_sincos_pos_embed_from_grid_torch(self.dim, wavelengths_nm))


class _RadarProjector(nn.Module):
    """Map radar orbit and polarization keys to ``(C, D)`` channel embeddings."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        for orbit in ("asc", "des"):
            for pol in _POLARIZATIONS:
                self.register_parameter(f"{orbit}_{pol}_param", nn.Parameter(torch.zeros(dim)))
        self.mlp = _projection_mlp(dim)

    @override
    def forward(self, channels: tuple[str, ...]) -> torch.Tensor:
        """Encode ``C`` radar channel keys into ``(C, D)`` embeddings."""
        return self.mlp(torch.stack([getattr(self, f"{key}_param") for key in channels]))


class _ScaleResampler(nn.Module):
    """Bilinear resampling refined by a scale-conditioned mixture of 1x1 convolutions."""

    def __init__(self, dim: int, num_experts: int = 4) -> None:
        super().__init__()
        self.dim = dim
        self.experts = nn.ModuleList(nn.Conv2d(dim, dim, 1) for _ in range(num_experts))
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim // 4), nn.GELU(), nn.Linear(dim // 4, num_experts)
        )
        self.temperature = nn.Parameter(torch.tensor(0.7))

    @override
    def forward(self, x: torch.Tensor, scale: float, grid: int) -> torch.Tensor:
        """Resample ``(B, D, H, W)`` by ``scale`` onto a ``(grid, grid)`` map."""
        if abs(x.shape[-1] * scale - grid) < 1e-6:
            base = F.interpolate(x, size=(grid, grid), mode="bilinear", align_corners=False)
        else:
            base = F.interpolate(x, scale_factor=scale, mode="bilinear", align_corners=False)
        log_scale = torch.tensor([scale], device=base.device, dtype=base.dtype).log()
        scale_embed = get_1d_sincos_pos_embed_from_grid_torch(self.dim, log_scale)
        weights = (self.mlp(scale_embed) / self.temperature.clamp(min=1e-3)).softmax(dim=-1)[0]
        out = base
        for weight, expert in zip(weights, self.experts, strict=True):
            out = out + weight * expert(base)
        return out


class RamenBench(BenchModel):
    """RAMEN ViT-B encoder for optical and Sentinel-1 dB inputs.

    Channels are grouped by sensor, projected per pixel from wavelengths or radar polarizations,
    resampled from ``input_gsd`` to ``target_gsd``, and encoded by a shared ViT-B. Classification
    concatenates per-modality mean tokens (width ``768 * M``); segmentation hooks ``norm`` and
    intermediate ``blocks.<i>`` via :meth:`tokens_to_grid`.

    Args:
        bands: Ordered ``BandSpec`` list describing the input channels.
        input_gsd: Native pixel GSD in meters.
        target_gsd: Token-grid GSD in meters.
        max_tokens: Maximum total spatial tokens accepted across modalities.
        pretrained: Load the pinned, SHA-256-verified checkpoint.
        checkpoint_path: Local checkpoint file to verify and load instead of downloading.
        normalization: Input normalization strategy (dataset z-score by default).
        gsd_scale: Ratio of native tile side to resized input side, supplied by the runner.
    """

    wants_gsd_scale = True

    def __init__(  # noqa: PLR0913 - public YAML options
        self,
        bands: list[BandSpec],
        *,
        input_gsd: float = 10.0,
        target_gsd: float = 40.0,
        max_tokens: int = 4096,
        pretrained: bool = True,
        checkpoint_path: str | Path | None = None,
        normalization: NormalizationStrategy | str = NormalizationStrategy.BANDSPEC_ZSCORE,
        gsd_scale: float = 1.0,
        **kwargs: object,
    ) -> None:
        if input_gsd <= 0 or target_gsd <= 0 or gsd_scale <= 0:
            raise ValueError("RAMEN input_gsd, target_gsd, and gsd_scale must be positive.")
        super().__init__(bands=bands, normalization=normalization, **kwargs)
        self.modalities = _route_bands(self.bands)
        self.input_gsd = input_gsd * gsd_scale
        self.target_gsd = target_gsd
        self.max_tokens = max_tokens
        # Keep SegmentationProbe dry runs within max_tokens on multi-modality inputs.
        self.probe_input_size = max(1, math.ceil(4 * self.target_gsd / self.input_gsd))

        dim, depth, heads = _ARCH["embed_dim"], _ARCH["depth"], _ARCH["num_heads"]
        self.embed_dim = dim
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.spectral_projector = _SpectralProjector(dim)
        self.radar_projector = _RadarProjector(dim)
        self.resampler = _ScaleResampler(dim)
        self.in_norm = nn.LayerNorm(dim, eps=1e-6)
        self.blocks = nn.ModuleList(
            Block(dim=dim, num_heads=heads, mlp_ratio=4.0, qkv_bias=True) for _ in range(depth)
        )
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        if pretrained:
            repo, filename, revision = _CHECKPOINT
            path = fetch_pinned_file(
                repo,
                filename,
                revision,
                load_checksums("ramen.sha256")[filename],
                local_path=checkpoint_path,
            )
            state = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
            self.load_state_dict(
                {k: v for k, v in state.items() if not k.startswith(_UNUSED_PREFIXES)}
            )

    def grid_side(self, side: int) -> int:
        """Return tokens per side for a ``side`` px tile, rejecting empty or over-budget grids."""
        # Small tolerance keeps exact native ratios intact after float gsd_scale multiplication.
        grid = int(side * (self.input_gsd / self.target_gsd) + 1e-6)
        tokens = len(self.modalities) * grid * grid
        if grid < 1 or tokens > self.max_tokens:
            raise ValueError(
                f"RAMEN would embed {side} px tiles at {self.input_gsd:g} m into {grid} x {grid} "
                f"tokens per modality ({tokens} total, max_tokens={self.max_tokens}) at "
                f"target_gsd={self.target_gsd:g}; adjust target_gsd."
            )
        return grid

    @override
    def encoded_input_hw(self, input_h: int, input_w: int) -> tuple[int, int]:
        """Return the square extent of the token grid, which can stop short of the tile."""
        span = round(self.grid_side(input_w) * self.target_gsd / self.input_gsd)
        return span, span

    def tokens_to_grid(self, tokens: torch.Tensor) -> torch.Tensor:
        """Reshape ``(B, 1 + M * g², D)`` tokens into a ``(B, M * D, g, g)`` feature map."""
        n_mod = len(self.modalities)
        grid = math.isqrt((tokens.shape[1] - 1) // n_mod)
        return tokens[:, 1:].unflatten(1, (n_mod, grid, grid)).permute(0, 1, 4, 2, 3).flatten(1, 2)

    def _embed_modality(
        self,
        pixels: torch.Tensor,
        channels: tuple[float, ...] | tuple[str, ...],
        scale: float,
        grid: int,
    ) -> torch.Tensor:
        if all(isinstance(c, str) for c in channels):
            weight = self.radar_projector(channels)
        else:
            wavelengths = torch.tensor(channels, dtype=torch.float32, device=pixels.device)
            weight = self.spectral_projector(wavelengths)
        x = torch.einsum("bchw,cd->bdhw", pixels, weight.to(pixels.dtype))
        return self.in_norm(self.resampler(x, scale, grid).flatten(2).transpose(1, 2))

    @override
    def _forward_patch_features(self, images: torch.Tensor) -> torch.Tensor:
        """Embed ``(B, C, H, W)`` into ``(B, M * D)`` modality-concatenated mean tokens."""
        side = require_square_tiles("RAMEN", images)
        grid = self.grid_side(side)
        scale = self.input_gsd / self.target_gsd
        tokens = torch.cat(
            [self._embed_modality(images[:, idx], ch, scale, grid) for idx, ch in self.modalities],
            dim=1,
        )
        res = torch.tensor([self.target_gsd], dtype=torch.float32, device=tokens.device)
        pos = get_2d_sincos_pos_embed_with_resolution(self.embed_dim, grid, res, cls_token=True).to(
            tokens.dtype
        )
        tokens = tokens + pos[:, 1:].repeat(1, len(self.modalities), 1)
        cls = (self.cls_token + pos[:, :1]).expand(tokens.shape[0], -1, -1)
        x = torch.cat([cls, tokens], dim=1)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return x[:, 1:].unflatten(1, (len(self.modalities), -1)).mean(dim=2).flatten(1)
