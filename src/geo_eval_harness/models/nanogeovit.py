"""NanoGeoViT v2: Multimodal, multi-resolution Vision Transformer encoder (~1.22M params)."""

from pathlib import Path
from typing import cast, override

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from geo_eval_harness.bands import BandCompatibilityError, BandSpec
from geo_eval_harness.hub import fetch_pinned_file

from ._input_units import InputUnit, detect_input_unit, to_rgb_display_scale
from ._normalization import NormalizationStrategy
from .interface import BenchModel

_HF_REPO_ID = "shivakumarinduri/nanogeovit"
_HF_FILENAME = "model.safetensors"
_HF_REVISION = "15682a5f83879b4b7691f1462da7d53397036d68"
_HF_SHA256 = "ba00497dbcc95804cfdc8da73bddf02321f03d43f09a06983a9c02a34bd3f9ec"

_RGB_WAVELENGTHS_UM = (0.665, 0.560, 0.490)
_BAND_WAVELENGTH_UM = {
    "coastal": 0.443,
    "coastal_aerosol": 0.443,
    "b01": 0.443,
    "blue": 0.490,
    "b02": 0.490,
    "green": 0.560,
    "b03": 0.560,
    "red": 0.665,
    "b04": 0.665,
    "rededge1": 0.705,
    "red_edge_1": 0.705,
    "b05": 0.705,
    "rededge2": 0.740,
    "red_edge_2": 0.740,
    "b06": 0.740,
    "rededge3": 0.783,
    "red_edge_3": 0.783,
    "b07": 0.783,
    "nir": 0.842,
    "b08": 0.842,
    "nir08": 0.865,
    "red_edge_4": 0.865,
    "b8a": 0.865,
    "nir09": 0.945,
    "water_vapour": 0.945,
    "b09": 0.945,
    "cirrus": 1.375,
    "b10": 1.375,
    "swir16": 1.610,
    "swir_1": 1.610,
    "b11": 1.610,
    "swir22": 2.190,
    "swir_2": 2.190,
    "b12": 2.190,
    "vh": 54050.0,
    "vv": 54050.0,
}


class WavelengthPatchEmbed(nn.Module):
    """Band-agnostic patch embedding conditioned on channel center wavelengths."""

    def __init__(self, patch: int = 8, dim: int = 128) -> None:
        super().__init__()
        self.patch = patch
        self.dim = dim
        self.spatial_proj = nn.Conv2d(1, dim, kernel_size=patch, stride=patch)
        self.wl_mlp = nn.Sequential(
            nn.Linear(1, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, dim * 2),
        )

    @override
    def forward(self, x: torch.Tensor, wavelengths: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        """Project multi-band inputs into wavelength-conditioned patch tokens."""
        b, c, h, w = x.shape
        gh, gw = h // self.patch, w // self.patch
        feat = self.spatial_proj(x.reshape(b * c, 1, h, w)).view(b, c, self.dim, gh, gw)
        wl = torch.log(wavelengths.to(x.device, x.dtype).clamp_min(0.1)).unsqueeze(-1)
        film = self.wl_mlp(wl).view(1, c, 2, self.dim, 1, 1)
        feat = feat * (1.0 + film[:, :, 0]) + film[:, :, 1]
        tokens = feat.mean(dim=1).flatten(2).transpose(1, 2)
        return tokens, gh, gw


class TransformerBlock(nn.Module):
    """Pre-norm multi-head self-attention + MLP block."""

    def __init__(
        self, dim: int = 128, heads: int = 4, mlp_ratio: int = 4, drop: float = 0.0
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
    """Multimodal, multi-resolution 6-layer Vision Transformer (1.22M params)."""

    def __init__(  # noqa: PLR0913 - architecture hyperparameters
        self,
        base_grid: int = 8,
        patch: int = 8,
        dim: int = 128,
        depth: int = 6,
        heads: int = 4,
        mlp_ratio: int = 4,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.patch_size = patch
        self.base_grid = base_grid
        self.dim = dim
        self.patch = WavelengthPatchEmbed(patch=patch, dim=dim)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, 1 + base_grid * base_grid, dim))
        nn.init.trunc_normal_(self.cls, std=0.02)
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList(
            [TransformerBlock(dim, heads, mlp_ratio, drop) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(dim)

    def _interp_pos(self, gh: int, gw: int) -> torch.Tensor:
        cls_pos = self.pos[:, :1]
        if gh == self.base_grid and gw == self.base_grid:
            return self.pos
        grid_pos = (
            self.pos[:, 1:].transpose(1, 2).reshape(1, self.dim, self.base_grid, self.base_grid)
        )
        grid_pos = F.interpolate(grid_pos, size=(gh, gw), mode="bicubic", align_corners=False)
        return torch.cat([cls_pos, grid_pos.flatten(2).transpose(1, 2)], dim=1)

    def encode(
        self, x: torch.Tensor, wavelengths: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, int, int]:
        """Encode inputs into sequence tokens ``(B, 1 + N, dim)`` and grid size."""
        if wavelengths is None:
            wavelengths = torch.tensor(
                _RGB_WAVELENGTHS_UM[: x.size(1)], device=x.device, dtype=x.dtype
            )
        tokens, gh, gw = self.patch(x, wavelengths)
        pos = self._interp_pos(gh, gw)
        cls = (self.cls + pos[:, :1]).expand(x.size(0), -1, -1)
        x_seq = torch.cat([cls, tokens + pos[:, 1:]], dim=1)
        for block in self.blocks:
            x_seq = block(x_seq)
        return self.norm(x_seq), gh, gw

    def forward_features(
        self, x: torch.Tensor, wavelengths: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Return the 128-d pooled embedding."""
        x_seq, _, _ = self.encode(x, wavelengths=wavelengths)
        return 0.5 * (x_seq[:, 0] + x_seq[:, 1:].mean(dim=1))


class NanoGeoViTBench(BenchModel):
    """Multimodal, multi-resolution BenchModel wrapper for NanoGeoViT v2."""

    probe_input_size = 64
    _wavelengths: torch.Tensor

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

        selected: list[int] = []
        wls: list[float] = []
        opt_local: list[int] = []
        sar_local: list[int] = []
        for idx, b in enumerate(bands):
            name = b.name.lower()
            wl = _BAND_WAVELENGTH_UM.get(name)
            if wl is None and b.wavelength_um is not None:
                wl = float(b.wavelength_um)
            if wl is not None:
                local_i = len(selected)
                selected.append(idx)
                wls.append(wl)
                if name in ("vh", "vv") or b.sensor == "s1":
                    sar_local.append(local_i)
                else:
                    opt_local.append(local_i)

        if not selected:
            raise BandCompatibilityError(
                f"NanoGeoViT requires optical/SAR bands; got {[b.name for b in bands]}."
            )

        self._indices = selected
        self._opt_local = opt_local
        self._sar_local = sar_local
        self.register_buffer(
            "_wavelengths", torch.tensor(wls, dtype=torch.float32), persistent=False
        )
        self._opt_unit = (
            detect_input_unit([bands[selected[i]] for i in opt_local])
            if (self.handles_own_normalization and opt_local)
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
            state = (
                torch.load(path, map_location="cpu", weights_only=True)
                if path.suffix == ".pt"
                else load_file(str(path))
            )
            if isinstance(state, dict) and "encoder" in state:
                state = state["encoder"]
            self.backbone.load_state_dict(cast("dict[str, torch.Tensor]", state))
        self.backbone.eval()

    @override
    def _forward_patch_features(self, images: torch.Tensor) -> torch.Tensor:
        x = images[:, self._indices].clone().float()
        if self.handles_own_normalization:
            if self._opt_local and self._opt_unit is not None:
                xo = x[:, self._opt_local]
                if self._opt_unit == InputUnit.S2_DN:
                    x[:, self._opt_local] = ((xo / 3558.0).clamp(0.0, 1.5) - 0.5) / 0.5
                else:
                    x[:, self._opt_local] = (to_rgb_display_scale(xo, self._opt_unit) - 0.5) / 0.5
            if self._sar_local:
                x[:, self._sar_local] = ((x[:, self._sar_local] - (-16.0)) / 6.0).clamp(-3.0, 3.0)
        return self.backbone.forward_features(x, wavelengths=self._wavelengths)
