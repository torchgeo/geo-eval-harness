"""OpenAerial-SAR-L, a frozen two-branch Sentinel-1 encoder."""

from typing import Any, cast, override

import timm
import torch
from safetensors.torch import load_file
from timm.models import FeatureInfo
from timm.models.vision_transformer import VisionTransformer
from torch import nn
from torch.nn import functional as F

from geo_eval_harness.bands import BandCompatibilityError, BandSpec
from geo_eval_harness.hub import fetch_pinned_file, load_checksums

from ._normalization import NormalizationStrategy
from .interface import BenchModel

REPO = "Yehuda-Rubin/OpenAerial-SAR-L"
REVISION = "d4b95bcaab888b7b5a184c0e0a893a64afff6f25"


class _Anchor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = timm.create_model(
            "vit_base_patch14_dinov2",
            pretrained=False,
            num_classes=0,
            in_chans=2,
            img_size=224,
            dynamic_img_size=True,
            dynamic_img_pad=True,
        )

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.new_tensor([-12.59, -20.26]).view(1, 2, 1, 1)
        std = x.new_tensor([5.26, 5.91]).view(1, 2, 1, 1)
        z = (((x - mean) / std + 2) / 4).clamp(0, 1)
        vit = cast(VisionTransformer, self.backbone)
        tokens = vit.forward_features(z)
        return tokens[:, vit.num_prefix_tokens :].mean(1)


class _Detail(nn.Module):
    mean: torch.Tensor
    std: torch.Tensor

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(1, 2, 1, 1))
        self.register_buffer("std", torch.ones(1, 2, 1, 1))
        self.backbone = timm.create_model(
            "convnext_femto", pretrained=False, in_chans=2, features_only=True, out_indices=(2, 3)
        )
        self.norms = nn.ModuleList(
            nn.LayerNorm(c) for c in cast(FeatureInfo, self.backbone.feature_info).channels()
        )

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        maps = self.backbone((x - self.mean) / self.std)
        return torch.cat([n(m.mean((2, 3))) for n, m in zip(self.norms, maps, strict=True)], 1)


class _SARLarge(nn.Module):
    """Encode a batch of Sentinel-1 VV/VH images in dB as 1,344 features."""

    weight: torch.Tensor

    def __init__(self) -> None:
        super().__init__()
        self.anchor = _Anchor()
        self.detail = _Detail()
        self.register_buffer("weight", torch.tensor(0.5))

    @override
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or images.shape[1] != 2 or not images.is_floating_point():
            raise ValueError("Expected floating-point [N, 2, H, W] VV/VH in dB")
        if images.shape[-2:] != (224, 224):
            images = F.interpolate(images, (224, 224), mode="bilinear", align_corners=False)
        a = F.normalize(self.anchor(images).float(), dim=1)
        b = F.normalize(self.detail(images).float(), dim=1)
        return torch.cat((a, self.weight * b), dim=1)


class OpenAerialSARLargeBench(BenchModel):
    """Return 1,344 features for VV/VH Sentinel-1 patches in dB.

    Use the packaged preset for classification. Each branch handles its own normalization.
    """

    handles_own_normalization = True
    fixed_normalization = NormalizationStrategy.MODEL_NATIVE

    def __init__(
        self,
        bands: list[BandSpec],
        *,
        pretrained: bool = True,
        normalization: NormalizationStrategy | str = NormalizationStrategy.MODEL_NATIVE,
        local_path: str | None = None,
        **kwargs: Any,
    ) -> None:
        if [b.name for b in bands] != ["vv", "vh"] or any(b.unit != "db" for b in bands):
            raise BandCompatibilityError("Expected VV and VH in dB, in that order.")
        super().__init__(bands=bands, normalization=normalization, **kwargs)
        self.backbone = _SARLarge()
        if pretrained:
            name = "model.safetensors"
            digest = load_checksums("openaerial_sar_l.sha256")[name]
            path = fetch_pinned_file(REPO, name, REVISION, digest, local_path=local_path)
            self.backbone.load_state_dict(load_file(str(path)), strict=True)
        self.backbone.eval().requires_grad_(False)

    @override
    def _forward_patch_features(self, images: torch.Tensor) -> torch.Tensor:
        return self.backbone(images).float()
