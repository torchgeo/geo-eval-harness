"""ImageStatsBench: per-channel image statistics as a feature vector."""

from typing import override

import torch

from ._normalization import NormalizationStrategy
from .interface import BenchModel


class ImageStatsBench(BenchModel):
    """Return per-image statistics in order: mean, standard deviation, maximum, minimum.

    Returns *raw* sensor statistics: :meth:`normalize_inputs` is overridden
    to identity so the per-band magnitudes are preserved, and result rows
    record ``identity`` whatever ``normalization`` requests.

    If the linear probe selects an endpoint of the C grid, widen the range with
    ``c_log10_start`` or ``c_log10_stop`` under ``classification.linear`` in the run YAML.
    ``c_count`` sets the number of logarithmically spaced values to try.
    """

    fixed_normalization = NormalizationStrategy.IDENTITY

    @override
    def normalize_inputs(self, images: torch.Tensor) -> torch.Tensor:
        """Identity — this model intentionally exposes raw sensor statistics."""
        return images

    @override
    def _forward_patch_features(
        self,
        images: torch.Tensor,
    ) -> torch.Tensor:
        """Return per-channel image statistics (mean, std, max, min)."""
        feats = torch.cat(
            [
                torch.mean(images, dim=(2, 3)),
                torch.std(images, dim=(2, 3), correction=0),
                torch.amax(images, dim=(2, 3)),
                torch.amin(images, dim=(2, 3)),
            ],
            dim=1,
        )
        return feats
