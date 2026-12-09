"""Kuro Siwo (GeoBench V2) benchmark dataset."""

from typing import Any, ClassVar, override

import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset

from ..temporal.series import TemporalSeries
from .base import BandSpec
from .geobench_v2 import GeoBenchv2, _V2Dataset

#: Upstream SAR acquisitions in calendar order: two before the flood event and one after it.
SAR_STEPS = ("pre_1", "pre_2", "post")


class _SeriesDataset(Dataset[TemporalSeries]):
    """Yield each Kuro Siwo tile as a :class:`TemporalSeries` of its three SAR acquisitions.

    The static DEM, when selected, is appended to every frame after the SAR channels.
    """

    def __init__(self, dataset: GeoBenchv2) -> None:
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    @override
    def __getitem__(self, index: int) -> TemporalSeries:
        sample = self.dataset[index]
        dem = sample.get("image_dem")
        frames = torch.stack(
            [
                sample[f"image_{step}"]
                if dem is None
                else torch.cat([sample[f"image_{step}"], dem])
                for step in SAR_STEPS
            ]
        ).float()
        inner: Any = self.dataset._inner
        year = pd.Timestamp(inner.data_df["flood_date"].iloc[index]).year
        return TemporalSeries(
            frames=frames,
            doy=torch.arange(1, len(SAR_STEPS) + 1, dtype=torch.long),
            year=torch.full((len(SAR_STEPS),), year, dtype=torch.long),
            frame_valid=torch.ones(len(SAR_STEPS), dtype=torch.bool),
            mask=sample["mask"],
        )


class KuroSiwo(_V2Dataset):
    """SAR flood mapping segmentation (4 classes).

    Upstream provides three SAR dates and a static DEM.

    Its stacked output fails when SAR and DEM have different channel counts.

    Join post-event SAR and optional DEM as ``(C, H, W)`` instead.

    Classes: 0 no data, 1 no water, 2 permanent water, 3 flood. Time-series runs treat class 0
    as void; image runs score it as a class.
    """

    band_order_strategy = "by_sensor"
    upstream_kwargs: ClassVar[dict[str, object]] = {
        "return_stacked_image": False,
        "time_step": ["post"],
    }
    supports_series = True
    void_class = 0
    #: The release records only the flood event date, not the date of each SAR acquisition.
    has_dates = False

    name = "kuro_siwo"
    task = "segmentation"
    num_classes = 4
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
        """Join post-event SAR and optional DEM into a ``(C, H, W)`` image.

        Place ``image_post`` channels before ``image_dem`` and remove the original keys.
        """
        modalities: list[torch.Tensor] = [
            sample.pop(key) for key in ("image_post", "image_dem") if key in sample
        ]
        if modalities:
            sample["image"] = (
                modalities[0] if len(modalities) == 1 else torch.cat(modalities, dim=0)
            )
        return sample

    @override
    def get_series_dataset(
        self,
        split: str,
        *,
        bands: tuple[str, ...] | None = None,
        partition: str = "default",
        cloud_mask: bool = False,
    ) -> Dataset[TemporalSeries]:
        """Return the two pre-event and the post-event SAR frames of each tile as a series.

        The release dates only the flood event, so frames are numbered by position: ``doy`` is
        1, 2, and 3 for the first pre-event, second pre-event, and post-event acquisition, and
        ``year`` is the event's year. Calendar input configurations therefore fold all three
        frames into January. The DEM, when selected, is repeated on every frame after the SAR
        channels, so the last frame equals the :meth:`get_dataset` image. All frames are valid
        and ``pixel_valid`` is ``None``; upstream zeroes the pixels it marks invalid.

        Raises:
            ValueError: If no SAR band is selected, or ``cloud_mask`` is set.
        """
        del partition
        if cloud_mask:
            raise ValueError(f"{self.name} is SAR only and has no cloud masks.")
        band_order = self.build_band_order(bands)
        if not isinstance(band_order, dict) or "sar" not in band_order:
            raise ValueError(f"{self.name} series need at least one SAR band.")
        return _SeriesDataset(
            GeoBenchv2(
                root=self.data_root(),
                dataset_name=self.name,
                split=split,
                band_order=band_order,
                data_normalizer=nn.Identity,
                download=False,
                return_stacked_image=False,
                time_step=list(SAR_STEPS),
            )
        )
