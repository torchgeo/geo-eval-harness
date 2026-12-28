"""OpenAerial-SAR-T, a ConvNeXt-Femto Sentinel-1 encoder distilled from SoftCon ViT-B/14.

The student starts from random weights and learns the teacher's image embedding on unlabeled
SSL4EO-S12 Sentinel-1 crops. Weights come from ``Yehuda-Rubin/OpenAerial-SAR-T`` on
Hugging Face at a pinned revision.
"""

from typing import Any, cast, override

import timm
import torch
from safetensors.torch import load_file
from timm.models import FeatureInfo
from torch import nn

from geo_eval_harness.bands import BandCompatibilityError, BandSpec
from geo_eval_harness.hub import fetch_pinned_file, load_checksums

from ._normalization import NormalizationStrategy
from .interface import BenchModel

OPENAERIAL_SAR_REPO = "Yehuda-Rubin/OpenAerial-SAR-T"
OPENAERIAL_SAR_REVISION = "16c4e905adf23acfc8012b5544e6bf85c555b086"


class _Student(nn.Module):
    """(B, 2, H, W) VV/VH in dB to the pooled, normalized maps of the last two stages."""

    mean: torch.Tensor
    std: torch.Tensor

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(1, 2, 1, 1))
        self.register_buffer("std", torch.ones(1, 2, 1, 1))
        self.backbone = timm.create_model(
            "convnext_femto", pretrained=False, in_chans=2, features_only=True, out_indices=(2, 3)
        )
        channels = cast(FeatureInfo, self.backbone.feature_info).channels()
        self.norms = nn.ModuleList(nn.LayerNorm(c) for c in channels)

    @override
    def forward(self, db: torch.Tensor) -> torch.Tensor:
        maps = self.backbone((db - self.mean) / self.std)
        pooled = [norm(m.mean((2, 3))) for norm, m in zip(self.norms, maps, strict=True)]
        return torch.cat(pooled, dim=1)


class OpenAerialSARBench(BenchModel):
    """576-d image embedding of OpenAerial-SAR-T.

    Inputs must be Sentinel-1 VV and VH, in that order, in dB. The channel statistics are part of
    the weights, so ``normalization`` is not used.

    Args:
        bands: Ordered :class:`BandSpec` list, VV then VH, declared in dB.
        pretrained: Download and strictly load the pinned released weights.
        normalization: Accepted for the common interface; the model normalizes itself.
        **kwargs: Forwarded to :class:`BenchModel`.
    """

    handles_own_normalization = True
    fixed_normalization = NormalizationStrategy.MODEL_NATIVE

    def __init__(
        self,
        bands: list[BandSpec],
        *,
        pretrained: bool = True,
        normalization: NormalizationStrategy | str = NormalizationStrategy.MODEL_NATIVE,
        **kwargs: Any,
    ) -> None:
        if [b.name for b in bands] != ["vv", "vh"] or any(b.unit != "db" for b in bands):
            raise BandCompatibilityError(
                "OpenAerial-SAR-T expects Sentinel-1 VV and VH, in that order, in dB."
            )
        super().__init__(bands=bands, normalization=normalization, **kwargs)
        self.backbone = _Student()
        if pretrained:
            paths = {
                name: fetch_pinned_file(OPENAERIAL_SAR_REPO, name, OPENAERIAL_SAR_REVISION, digest)
                for name, digest in load_checksums("openaerial_sar.sha256").items()
            }
            self.backbone.load_state_dict(load_file(paths["model.safetensors"]))
        self.backbone.eval()

    @override
    def _forward_patch_features(self, images: torch.Tensor) -> torch.Tensor:
        return self.backbone(images).float()
