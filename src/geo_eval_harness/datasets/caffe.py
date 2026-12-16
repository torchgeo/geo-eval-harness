"""CaFFe (GeoBench V2) benchmark dataset."""

from typing import Any, ClassVar, override

import torch

from .base import BandSpec
from .geobench_v2 import _V2Dataset

# Statistics of the single grayscale (SAR amplitude) channel, shared by its RGB copies.
_GRAY_MEAN = 68.4868
_GRAY_STD = 82.7774
_GRAY_MIN = 0
_GRAY_MAX = 255


class CaFFe(_V2Dataset):
    """Grayscale calving-front segmentation (3 classes), served as a 3-channel RGB-like image.

    Classes: rock, glacier, ocean/ice melange. GeoBench V2 labels N/A pixels as 0 and shifts real
    classes to 1..3; :meth:`canonicalize_sample` maps 0 to ``ignore_label`` and 1..3 to 0..2 so
    N/A pixels are excluded from loss and metrics.

    The imagery is single-channel SAR amplitude. Every model gets the same input by repeating the
    gray channel into ``red``/``green``/``blue`` band specs without wavelengths, like the RGB-only
    SpaceNet7, so each model uses its standard RGB setup (timm stems, DOFA/Panopticon default RGB
    wavelengths, TerraMind's RGB modality, OlmoEarth's aerial RGB path). Pseudo-RGB from SAR is a
    modeling choice; selecting fewer bands gives fewer copies of the same channel.
    """

    name = "caffe"
    task = "segmentation"
    num_classes = 3
    no_data_label = 0
    ignore_label = 255
    rgb_bands: ClassVar[list[str]] = ["red", "green", "blue"]
    split_sizes: ClassVar[dict[str, int]] = {"train": 4000, "val": 1000, "test": 2000}

    bands: ClassVar[list[BandSpec]] = [
        BandSpec(
            "aerial",
            name,
            "gray",
            mean=_GRAY_MEAN,
            std=_GRAY_STD,
            min=_GRAY_MIN,
            max=_GRAY_MAX,
        )
        for name in ("red", "green", "blue")
    ]

    _copies: int = 3

    @override
    def build_band_order(self, bands: tuple[str, ...] | None) -> object:
        """Load the gray channel once; :meth:`canonicalize_sample` repeats it per selected band."""
        self._copies = len(self.select_band_specs(bands))
        return ["gray"]

    @override
    def canonicalize_sample(self, sample: dict[str, Any]) -> dict[str, Any]:
        """Repeat the ``(1, H, W)`` gray image per selected band and ignore N/A mask pixels."""
        image = torch.as_tensor(sample["image"])
        sample["image"] = image.repeat(self._copies, *([1] * (image.ndim - 1)))
        mask = sample.get("mask")
        if mask is not None:
            mask = torch.as_tensor(mask)
            sample["mask"] = torch.where(mask == self.no_data_label, self.ignore_label, mask - 1)
        return sample
