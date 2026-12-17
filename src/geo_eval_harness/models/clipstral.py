"""Mistral Clipstral (Mistral-Multimodal-Embed-1B) vision encoder wrapper."""

from typing import override

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from timm.data.constants import OPENAI_CLIP_MEAN, OPENAI_CLIP_STD
from torchvision.transforms import functional as TF

from geo_eval_harness.bands import BandCompatibilityError, BandSpec
from geo_eval_harness.hub import fetch_pinned_file, load_checksums

from ._band_mapping import is_ordered_rgb
from ._input_units import detect_input_unit, to_rgb_display_scale
from ._normalization import NormalizationStrategy
from .interface import BenchModel

CLIPSTRAL_REPO = "mistralai/Mistral-Multimodal-Embed-1B"
CLIPSTRAL_REVISION = "bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff"
CLIPSTRAL_WEIGHTS = "model.safetensors"

_CLIP_MEAN = list(OPENAI_CLIP_MEAN)
_CLIP_STD = list(OPENAI_CLIP_STD)
_VISION_PREFIX = "vision_model."


def _precompute_freqs_cis_2d(
    dim: int, height: int, width: int, theta: float, device: torch.device
) -> torch.Tensor:
    """Return 2D RoPE frequencies flattened to ``(height * width, dim // 2)``."""
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
    h = torch.arange(height, device=device, dtype=torch.float32)
    w = torch.arange(width, device=device, dtype=torch.float32)
    freqs_h = torch.outer(h, freqs[::2])
    freqs_w = torch.outer(w, freqs[1::2])
    freqs_2d = torch.cat(
        [
            freqs_h[:, None, :].repeat(1, width, 1),
            freqs_w[None, :, :].repeat(height, 1, 1),
        ],
        dim=-1,
    )
    return torch.polar(torch.ones_like(freqs_2d), freqs_2d).reshape(height * width, dim // 2)


def _apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    """Apply 2D RoPE to a ``(B, seq, n_heads, head_dim)`` tensor."""
    x_complex = torch.view_as_complex(x.float().reshape(*x.shape[:-1], x.shape[-1] // 2, 2))
    freqs = freqs_cis.view(1, x.shape[1], 1, x.shape[-1] // 2)
    return torch.view_as_real(x_complex * freqs).flatten(3).type_as(x)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x.float(), (x.shape[-1],), eps=self.eps).type_as(x) * self.weight


class _SwiGLUMLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _Attention(nn.Module):
    def __init__(self, dim: int, n_heads: int, head_dim: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.q_proj = nn.Linear(dim, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(dim, n_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(dim, n_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, dim, bias=False)

    def forward(self, x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        q = _apply_rotary_emb(
            self.q_proj(x).view(bsz, seqlen, self.n_heads, self.head_dim), freqs_cis
        )
        k = _apply_rotary_emb(
            self.k_proj(x).view(bsz, seqlen, self.n_heads, self.head_dim), freqs_cis
        )
        v = self.v_proj(x).view(bsz, seqlen, self.n_heads, self.head_dim)
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        )
        return self.o_proj(out.transpose(1, 2).reshape(bsz, seqlen, self.n_heads * self.head_dim))


class _TransformerBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, head_dim: int, hidden_dim: int, eps: float) -> None:
        super().__init__()
        self.input_layernorm = _RMSNorm(dim, eps)
        self.self_attn = _Attention(dim, n_heads, head_dim)
        self.post_attention_layernorm = _RMSNorm(dim, eps)
        self.mlp = _SwiGLUMLP(dim, hidden_dim)

    def forward(self, x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), freqs_cis)
        return x + self.mlp(self.post_attention_layernorm(x))


class _PatchMerger(nn.Module):
    def __init__(self, dim: int, spatial_merge_size: int) -> None:
        super().__init__()
        self.spatial_merge_size = spatial_merge_size
        self.merging_layer = nn.Linear(dim * spatial_merge_size**2, dim, bias=False)

    def forward(self, x: torch.Tensor, grid_h: int, grid_w: int) -> torch.Tensor:
        bsz, _, dim = x.shape
        s = self.spatial_merge_size
        img = x.view(bsz, grid_h, grid_w, dim).permute(0, 3, 1, 2)
        unfolded = F.unfold(img, kernel_size=s, stride=s).transpose(1, 2)
        return self.merging_layer(unfolded)


class ClipstralVisionEncoder(nn.Module):
    """Vision tower of ``mistralai/Mistral-Multimodal-Embed-1B``."""

    def __init__(  # noqa: PLR0913 - architecture dimensions mirror upstream config.json
        self,
        *,
        num_channels: int = 3,
        patch_size: int = 14,
        spatial_merge_size: int = 2,
        vision_dim: int = 1024,
        projection_dim: int = 1024,
        num_layers: int = 24,
        num_heads: int = 8,
        head_dim: int = 128,
        intermediate_size: int = 4096,
        norm_eps: float = 1e-5,
        rope_theta: float = 10000.0,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.spatial_merge_size = spatial_merge_size
        self.grid_unit = patch_size * spatial_merge_size
        self.head_dim = head_dim
        self.rope_theta = rope_theta

        self.patch_conv = nn.Conv2d(
            num_channels, vision_dim, kernel_size=patch_size, stride=patch_size, bias=False
        )
        self.ln_pre = _RMSNorm(vision_dim, norm_eps)
        self.layers = nn.ModuleList(
            _TransformerBlock(vision_dim, num_heads, head_dim, intermediate_size, norm_eps)
            for _ in range(num_layers)
        )
        self.pre_mm_projector_norm = _RMSNorm(vision_dim, norm_eps)
        self.patch_merger = _PatchMerger(vision_dim, spatial_merge_size)
        self.contrastive_pre_norm = _RMSNorm(vision_dim, norm_eps)
        self.visual_projection = nn.Linear(vision_dim, projection_dim, bias=False)

    def encode_patches(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        """Encode ``(B, 3, H, W)`` into merged patch tokens and their spatial grid."""
        height, width = pixel_values.shape[-2], pixel_values.shape[-1]
        if height % self.grid_unit != 0 or width % self.grid_unit != 0:
            raise ValueError(
                f"Clipstral requires H and W divisible by {self.grid_unit}, "
                f"got ({height}, {width})."
            )
        x = self.patch_conv(pixel_values.to(self.patch_conv.weight.dtype))
        grid_h, grid_w = x.shape[-2], x.shape[-1]
        x = self.ln_pre(x.flatten(2).transpose(1, 2))
        freqs_cis = _precompute_freqs_cis_2d(
            self.head_dim, grid_h, grid_w, self.rope_theta, x.device
        )
        for layer in self.layers:
            x = layer(x, freqs_cis)
        x = self.patch_merger(self.pre_mm_projector_norm(x), grid_h, grid_w)
        return x, grid_h // self.spatial_merge_size, grid_w // self.spatial_merge_size

    def forward(self, pixel_values: torch.Tensor, *, normalize: bool = True) -> torch.Tensor:
        """Return pooled 1024-d image embeddings."""
        x, _, _ = self.encode_patches(pixel_values)
        x = self.contrastive_pre_norm(x).amax(dim=1)
        embeds = self.visual_projection(x).float()
        return F.normalize(embeds, p=2, dim=-1) if normalize else embeds


def _load_vision_state_dict(checkpoint: str) -> dict[str, torch.Tensor]:
    """Read only ``vision_model.*`` tensors from the combined safetensors checkpoint."""
    state: dict[str, torch.Tensor] = {}
    with safe_open(checkpoint, framework="pt", device="cpu") as handle:
        for key in list(handle.keys()):
            if key.startswith(_VISION_PREFIX):
                state[key.removeprefix(_VISION_PREFIX)] = handle.get_tensor(key)
    return state


class ClipstralBench(BenchModel):
    """Mistral Clipstral vision encoder with verified Hugging Face weights."""

    def __init__(  # noqa: PLR0913 - public checkpoint and readout options
        self,
        bands: list[BandSpec],
        *,
        repo_id: str = CLIPSTRAL_REPO,
        filename: str = CLIPSTRAL_WEIGHTS,
        revision: str = CLIPSTRAL_REVISION,
        pretrained: bool = True,
        checkpoint_path: str | None = None,
        normalize: bool = True,
        normalization: NormalizationStrategy | str = NormalizationStrategy.MODEL_NATIVE,
    ) -> None:
        if not is_ordered_rgb(bands):
            raise BandCompatibilityError(
                "Clipstral expects RGB channels in order. Use --bands rgb."
            )
        self.handles_own_normalization = normalization == NormalizationStrategy.MODEL_NATIVE
        super().__init__(bands, normalization)
        self._input_unit = detect_input_unit(bands) if self.handles_own_normalization else None
        self.normalize = normalize
        self.backbone = ClipstralVisionEncoder()
        if pretrained:
            digest = load_checksums("clipstral.sha256")[filename]
            path = fetch_pinned_file(
                repo_id, filename, revision, digest, local_path=checkpoint_path
            )
            self.backbone.load_state_dict(
                _load_vision_state_dict(str(path)), strict=True, assign=True
            )
        self.backbone.eval()

    @override
    def normalize_inputs(self, images: torch.Tensor) -> torch.Tensor:
        """Apply CLIP display-scale normalization under ``model_native``."""
        if self._input_unit is None:
            return super().normalize_inputs(images)
        return TF.normalize(to_rgb_display_scale(images, self._input_unit), _CLIP_MEAN, _CLIP_STD)

    @override
    def _forward_patch_features(self, images: torch.Tensor) -> torch.Tensor:
        """Return Clipstral image embeddings of shape ``(B, 1024)``."""
        return self.backbone(images, normalize=self.normalize)
