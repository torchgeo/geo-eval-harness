"""Kuro Siwo (GeoBench V2) benchmark dataset."""

from typing import Any, ClassVar, override

import torch

from .base import BandSpec
from .geobench_v2 import _V2Dataset


class KuroSiwo(_V2Dataset):
    """SAR flood mapping segmentation (3 classes).

    Classes: no water, permanent water, flood. GeoBench V2 labels no-data pixels as 0 and shifts
    real classes to 1..3; :meth:`canonicalize_sample` maps 0 to ``ignore_label`` and 1..3 to 0..2
    so no-data pixels are excluded from loss and metrics.

    Upstream provides three SAR dates and a static DEM. Its stacked output fails when SAR and DEM
    have different channel counts. Join post-event SAR and optional DEM as ``(C, H, W)`` instead,
    replacing int16 ``-32768`` DEM no-data pixels with the sample's valid DEM mean.
    """

    band_order_strategy = "by_sensor"
    upstream_kwargs: ClassVar[dict[str, object]] = {
        "return_stacked_image": False,
        "time_step": ["post"],
    }

    name = "kuro_siwo"
    dem_no_data = -32768
    task = "segmentation"
    num_classes = 3
    no_data_label = 0
    ignore_label = 255
    rgb_bands: ClassVar[list[str]] = ["vv", "vh"]
    split_sizes: ClassVar[dict[str, int]] = {"train": 4000, "val": 1000, "test": 2000}

    # fmt: off
    bands: ClassVar[list[BandSpec]] = [
        BandSpec("sar", "vv", "vv", mean=0.1347, std=1.0677, min=0, max=2550.89, unit="linear_power"),
        BandSpec("sar", "vh", "vh", mean=0.0273, std=0.1723, min=0, max=530.453, unit="linear_power"),
        BandSpec("dem", "dem", "dem", mean=146.235, std=465.777, min=-32768, max=1690.83),
    ]
    # fmt: on

    @override
    def build_band_order(self, bands: tuple[str, ...] | None) -> object:
        """Group bands by sensor, rejecting DEM before SAR because samples join SAR first."""
        specs = self.select_band_specs(bands)
        if specs[0].sensor == "dem" and specs[-1].sensor != "dem":
            raise ValueError(
                f"{self.name} returns SAR before DEM; list dem last "
                f"(got {', '.join(spec.name for spec in specs)})."
            )
        return super().build_band_order(bands)

    @override
    def canonicalize_sample(self, sample: dict[str, Any]) -> dict[str, Any]:
        """Join post-event SAR and optional DEM as ``(C, H, W)`` and ignore no-data mask pixels.

        Place ``image_post`` channels before ``image_dem`` and remove the original keys. Replace
        ``dem_no_data`` (-32768) pixels in ``image_dem`` with the mean of valid DEM pixels in the
        sample.
        """
        dem = sample.get("image_dem")
        if dem is not None:
            dem = torch.as_tensor(dem, dtype=torch.float32)
            valid = dem != self.dem_no_data
            total = (dem * valid).sum((-2, -1), keepdim=True)
            fill = total / valid.sum((-2, -1), keepdim=True).clamp(min=1)
            sample["image_dem"] = torch.where(valid, dem, fill)
        modalities: list[torch.Tensor] = [
            sample.pop(key) for key in ("image_post", "image_dem") if key in sample
        ]
        if modalities:
            sample["image"] = (
                modalities[0] if len(modalities) == 1 else torch.cat(modalities, dim=0)
            )
        mask = sample.get("mask")
        if mask is not None:
            mask = torch.as_tensor(mask)
            sample["mask"] = torch.where(mask == self.no_data_label, self.ignore_label, mask - 1)
        return sample
