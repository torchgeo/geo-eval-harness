"""PASTIS (GeoBench V2) benchmark dataset."""

from collections.abc import Callable
from datetime import datetime
from typing import Any, ClassVar, cast, override

import torch
from torch.utils.data import Dataset

from .base import BandSpec
from .geobench_v2 import GeoBenchv2, _V2Dataset

#: Date slots of an ``all`` series; PASTIS tiles have at most 61 Sentinel-2 acquisitions.
_MAX_DATES = 64
#: The twelve calendar months before the last acquisitions (October 2019), as ``YYYYMM``.
_COMPOSITE_MONTHS = ("201811", "201812", *(f"2019{month:02d}" for month in range(1, 11)))


def _s2_dates(dataset: GeoBenchv2, index: int) -> list[str]:
    """Return the ``YYYYMMDD`` dates of one sample's Sentinel-2 acquisitions."""
    data_frame = getattr(dataset._inner, "data_df", None)
    if data_frame is None:
        raise TypeError("PASTIS loader does not expose acquisition metadata.")
    rows = data_frame.read(index)
    return [str(int(date)) for date in rows.loc[rows["tortilla:id"] == "s2", "dates"].iloc[0]]


def _timestamp(date: str) -> list[int]:
    """Return a ``YYYYMMDD`` date as OlmoEarth's ``(day, month - 1, year)``."""
    return [int(date[6:]), int(date[4:6]) - 1, int(date[:4])]


class _SeriesDataset(Dataset[dict[str, Any]]):
    """Return every Sentinel-2 acquisition, or calendar-month medians, with ``time_valid``.

    ``all`` left-aligns the acquisitions in :data:`_MAX_DATES` slots. ``monthly`` takes the
    per-pixel median of each month in :data:`_COMPOSITE_MONTHS`, dated the 15th; a month
    without acquisitions stays zero and invalid. ``timestamps`` holds each slot's
    ``(day, month - 1, year)``, zero for empty slots.
    """

    def __init__(self, dataset: Dataset[Any], source: GeoBenchv2, sampling: str) -> None:
        self.dataset = dataset
        self.source = source
        self.sampling = sampling

    def __len__(self) -> int:
        return len(self.source)

    @override
    def __getitem__(self, index: int) -> dict[str, Any]:
        dates = _s2_dates(self.source, index)
        if not 1 < len(dates) <= _MAX_DATES:
            raise ValueError(f"PASTIS sample {index} has {len(dates)} acquisitions.")
        # Upstream subsamples longer series and cannot pad its dates past a series' length, so it
        # loads exactly this sample's acquisitions.
        cast(Any, self.source._inner).num_time_steps = len(dates)
        sample = self.dataset[index]
        frames: torch.Tensor = sample["image"]
        if self.sampling == "all":
            image = frames.new_zeros(_MAX_DATES, *frames.shape[1:])
            image[: len(dates)] = frames
            valid = torch.arange(_MAX_DATES) < len(dates)
            timestamps = torch.zeros(_MAX_DATES, 3, dtype=torch.long)
            timestamps[: len(dates)] = torch.tensor([_timestamp(date) for date in dates])
        else:
            months = [date[:6] for date in dates]
            image = frames.new_zeros(len(_COMPOSITE_MONTHS), *frames.shape[1:])
            valid = torch.zeros(len(_COMPOSITE_MONTHS), dtype=torch.bool)
            for slot, month in enumerate(_COMPOSITE_MONTHS):
                picks = [i for i, m in enumerate(months) if m == month]
                if picks:
                    image[slot] = frames[picks].median(dim=0).values
                    valid[slot] = True
            timestamps = torch.tensor([_timestamp(f"{month}15") for month in _COMPOSITE_MONTHS])
            timestamps[~valid] = 0
        sample["image"] = image
        sample["time_valid"] = valid
        sample["timestamps"] = timestamps
        return sample


class _DatedSnapshotDataset(Dataset[dict[str, Any]]):
    """Attach the date of the S2 frame actually selected by the upstream loader."""

    def __init__(self, dataset: GeoBenchv2) -> None:
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    @override
    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.dataset[index]
        sample["doy"] = self._doy(index)
        return sample

    def _doy(self, index: int) -> torch.Tensor:
        dates = _s2_dates(self.dataset, index)
        if not dates:
            raise ValueError("PASTIS snapshot has no aligned Sentinel-2 acquisition date.")
        # _load_image selects index 0 for num_time_steps=1, not the documented last frame.
        date = datetime.strptime(dates[0], "%Y%m%d")
        return torch.tensor(date.timetuple().tm_yday, dtype=torch.long)


class PASTIS(_V2Dataset):
    """Sentinel-2 + SAR crop type segmentation (19 classes).

    Includes ascending and descending SAR orbit passes (``s1_asc``, ``s1_desc``). GeoBench V2
    labels void pixels as 19; :meth:`canonicalize_sample` maps them to ``ignore_label``, the
    default ``segmentation.ignore_index``, so they are excluded from loss and metrics.
    """

    band_order_strategy = "by_sensor"
    multi_temporal = True
    temporal_samplings: ClassVar[tuple[str, ...]] = ("monthly", "all")

    name = "pastis"
    task = "segmentation"
    num_classes = 19
    void_label = 19
    ignore_label = 255
    rgb_bands: ClassVar[list[str]] = ["b04", "b03", "b02"]
    split_sizes: ClassVar[dict[str, int]] = {"train": 1455, "val": 482, "test": 496}

    @override
    def canonicalize_sample(self, sample: dict[str, Any]) -> dict[str, Any]:
        """Ignore void pixels."""
        mask = sample.get("mask")
        if mask is not None:
            mask = torch.as_tensor(mask)
            sample["mask"] = mask.masked_fill(mask == self.void_label, self.ignore_label)
        return sample

    @override
    def get_dataset(
        self,
        split: str,
        *,
        partition: str = "default",
        bands: tuple[str, ...] | None = None,
        transform: Callable[..., Any] | None = None,
        time_steps: int | None = None,
        temporal_sampling: str = "even",
    ) -> Dataset[Any]:
        """Return snapshots with aligned S2 dates, an even series, or a dated S2 series."""
        if temporal_sampling != "even":
            if any(b.sensor != "s2" for b in self.select_band_specs(bands)):
                raise ValueError(f"temporal_sampling {temporal_sampling!r} needs S2 bands only.")
            series = super().get_dataset(
                split, partition=partition, bands=bands, transform=transform, time_steps=_MAX_DATES
            )
            source = getattr(series, "dataset", series)
            if not isinstance(source, GeoBenchv2):
                raise TypeError("PASTIS series dates require the GeoBench V2 adapter.")
            return _SeriesDataset(series, source, temporal_sampling)
        dataset = super().get_dataset(
            split, partition=partition, bands=bands, transform=transform, time_steps=time_steps
        )
        if time_steps not in (None, 1) or not any(
            b.sensor == "s2" for b in self.select_band_specs(bands)
        ):
            return dataset
        if not isinstance(dataset, GeoBenchv2):
            raise TypeError("PASTIS snapshot metadata requires the GeoBench V2 adapter.")
        return _DatedSnapshotDataset(dataset)

    # fmt: off
    bands: ClassVar[list[BandSpec]] = [
        BandSpec("s2", "b02", "B02", mean=982.691, std=1778.79, min=-951, max=15720, wavelength_um=0.49),
        BandSpec("s2", "b03", "B03", mean=1200.18, std=1748.09, min=0, max=15300, wavelength_um=0.56),
        BandSpec("s2", "b04", "B04", mean=1279.17, std=1815.64, min=-847, max=14267, wavelength_um=0.665),
        BandSpec("s2", "b05", "B05", mean=1579.55, std=1736.58, min=0, max=15177, wavelength_um=0.705),
        BandSpec("s2", "b06", "B06", mean=2426.65, std=1648.56, min=-182, max=14927, wavelength_um=0.74),
        BandSpec("s2", "b07", "B07", mean=2722.16, std=1643.11, min=0, max=14755, wavelength_um=0.783),
        BandSpec("s2", "b08", "B08", mean=2865.78, std=1656.39, min=-78, max=14618, wavelength_um=0.842),
        BandSpec("s2", "b8a", "B8A", mean=3008.59, std=1644.42, min=-33, max=14614, wavelength_um=0.865),
        BandSpec("s2", "b11", "B11", mean=2571.95, std=1417.26, min=-80, max=13079, wavelength_um=1.61),
        BandSpec("s2", "b12", "B12", mean=1728.94, std=1244.08, min=0, max=12155, wavelength_um=2.19),
        BandSpec("s1_asc", "vv_asc", "VV_asc", mean=-12.0529, std=3.3212, min=-35.6562, max=33.25, unit="db"),
        BandSpec("s1_asc", "vh_asc", "VH_asc", mean=-18.5074, std=3.5206, min=-41.5312, max=27.9844, unit="db"),
        BandSpec("s1_asc", "vv_vh_asc", "VV/VH_asc", mean=6.4544, std=3.3158, min=-15.4922, max=42.4688, unit="db"),
        BandSpec("s1_desc", "vv_desc", "VV_desc", mean=-12.1929, std=3.3645, min=-36.0312, max=29.0781, unit="db"),
        BandSpec("s1_desc", "vh_desc", "VH_desc", mean=-18.382, std=3.3468, min=-39.5312, max=18.6562, unit="db"),
        BandSpec("s1_desc", "vv_vh_desc", "VV/VH_desc", mean=6.189, std=3.2708, min=-21.0469, max=44.75, unit="db"),
    ]
    # fmt: on
