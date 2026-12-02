"""PASTIS (GeoBench V2) benchmark dataset."""

from collections.abc import Callable
from datetime import date, datetime
from pathlib import Path
from typing import Any, ClassVar, override

import h5py
import torch
from torch.utils.data import Dataset

from ..temporal.series import TemporalSeries
from .base import BandSpec
from .geobench_v2 import GeoBenchv2, _V2Dataset
from .pastis_clouds import load_pixel_valid

#: Tortilla row index and metadata id of each sensor's acquisition cube.
_SENSOR_ROWS: dict[str, tuple[int, str]] = {
    "s2": (0, "s2"),
    "s1_asc": (1, "s1a"),
    "s1_desc": (2, "s1d"),
}
_SEMANTIC_ROW = 3

#: Directory of the per-patch Sentinel-2 cloud-mask sidecars (``scripts/pastis_cloud_masks.py``).
CLOUD_MASK_ROOT = Path("data/pastis_scl")


def _acquisition_dates(rows: Any, tortilla_id: str) -> list[date]:
    """Return the acquisition dates the tortilla metadata lists for one sensor."""
    matching = rows.loc[rows["tortilla:id"] == tortilla_id, "dates"]
    if matching.empty:
        raise ValueError(f"PASTIS sample has no {tortilla_id!r} acquisition metadata.")
    return [datetime.strptime(str(int(value)), "%Y%m%d").date() for value in matching.iloc[0]]


def _nearest_indices(targets: list[date], candidates: list[date]) -> list[int]:
    """Return, for each target date, the index of the closest candidate (the earlier on ties)."""
    if not candidates:
        raise ValueError("PASTIS secondary sensor has no acquisitions to align.")
    return [
        min(range(len(candidates)), key=lambda j: abs((candidates[j] - target).days))
        for target in targets
    ]


class _SeriesDataset(Dataset[TemporalSeries]):
    """Yield each PASTIS patch as a :class:`TemporalSeries` of every primary acquisition.

    Secondary sensors contribute, at each primary date, their nearest acquisition in time as
    extra channels, so all selected bands share the primary schedule. With ``cloud_root``, each
    series carries the clear-pixel masks of its Sentinel-2 dates read from that directory.
    """

    def __init__(self, dataset: GeoBenchv2, primary: str, cloud_root: Path | None = None) -> None:
        self.dataset = dataset
        self.primary = primary
        self.cloud_root = cloud_root

    def patch_ids(self) -> list[int]:
        """Return the PASTIS patch id of every sample, in dataset order."""
        inner: Any = self.dataset._inner
        return [int(value) for value in inner.data_df["patch_id"]]

    def __len__(self) -> int:
        return len(self.dataset)

    @override
    def __getitem__(self, index: int) -> TemporalSeries:
        inner: Any = self.dataset._inner
        rows = inner.data_df.read(index)
        dates = _acquisition_dates(rows, _SENSOR_ROWS[self.primary][1])
        cubes = {}
        for sensor in inner.band_order:
            row, tortilla_id = _SENSOR_ROWS[sensor]
            with h5py.File(inner._return_byte_stream(rows.read(row)), "r") as handle:
                cube = torch.from_numpy(handle["data"][:]).float()
            sensor_dates = (
                dates if sensor == self.primary else _acquisition_dates(rows, tortilla_id)
            )
            if cube.shape[0] != len(sensor_dates):
                raise ValueError(
                    f"PASTIS sample {index} has {cube.shape[0]} {sensor} frames but "
                    f"{len(sensor_dates)} dates."
                )
            if sensor != self.primary:
                cube = cube[_nearest_indices(dates, sensor_dates)]
            cubes[sensor] = cube
        images = inner.rearrange_bands(cubes, inner.band_order)
        pixel_valid = None
        if self.cloud_root is not None:
            pixel_valid = load_pixel_valid(
                self.cloud_root,
                int(inner.data_df["patch_id"].iloc[index]),
                [d.year * 10000 + d.month * 100 + d.day for d in dates],
            )
        return TemporalSeries(
            frames=torch.cat([images[f"image_{sensor}"] for sensor in inner.band_order], dim=1),
            doy=torch.tensor([d.timetuple().tm_yday for d in dates], dtype=torch.long),
            year=torch.tensor([d.year for d in dates], dtype=torch.long),
            frame_valid=torch.ones(len(dates), dtype=torch.bool),
            mask=inner._load_semantic_targets(rows.read(_SEMANTIC_ROW)),
            pixel_valid=pixel_valid,
        )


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
        data_frame = getattr(self.dataset._inner, "data_df", None)
        if data_frame is None:
            raise TypeError("PASTIS loader does not expose acquisition metadata.")
        dates = _acquisition_dates(data_frame.read(index), "s2")
        if not dates:
            raise ValueError("PASTIS snapshot has no aligned Sentinel-2 acquisition date.")
        # _load_image selects index 0 for num_time_steps=1, not the documented last frame.
        return torch.tensor(dates[0].timetuple().tm_yday, dtype=torch.long)


class PASTIS(_V2Dataset):
    """Sentinel-2 + SAR crop type segmentation (20 classes).

    Includes ascending and descending SAR orbit passes (``s1_asc``, ``s1_desc``). Class 19 is
    void (unannotated parcels); class 0 is background and is scored.
    """

    band_order_strategy = "by_sensor"
    multi_temporal = True
    supports_series = True
    supports_cloud_mask = True
    void_class = 19

    name = "pastis"
    task = "segmentation"
    num_classes = 20
    rgb_bands: ClassVar[list[str]] = ["b04", "b03", "b02"]
    split_sizes: ClassVar[dict[str, int]] = {"train": 1455, "val": 482, "test": 496}

    @override
    def get_dataset(
        self,
        split: str,
        *,
        partition: str = "default",
        bands: tuple[str, ...] | None = None,
        transform: Callable[..., Any] | None = None,
        time_steps: int | None = None,
    ) -> Dataset[Any]:
        """Return snapshots with aligned S2 dates, leaving temporal protocols unchanged."""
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

    @override
    def get_series_dataset(
        self,
        split: str,
        *,
        bands: tuple[str, ...] | None = None,
        partition: str = "default",
        cloud_mask: bool = False,
    ) -> Dataset[TemporalSeries]:
        """Return every acquisition of each patch as a :class:`TemporalSeries`.

        The schedule follows Sentinel-2 when any S2 band is selected, otherwise the first
        selected sensor. Other sensors are aligned to it by nearest acquisition date and appended
        as channels in the order of ``bands``. All frames are valid. ``pixel_valid`` is ``None``
        unless ``cloud_mask`` attaches the Sentinel-2 clear-pixel masks of
        :data:`CLOUD_MASK_ROOT`, which applies to every channel of a frame. The ``even``
        compositor reproduces :meth:`get_dataset` with ``time_steps`` for the schedule sensor
        only; ``time_steps`` subsamples S1 on its own dates instead of aligning it by nearest date.

        Raises:
            ValueError: If no band is selected, or ``cloud_mask`` is set without an S2 band.
            FileNotFoundError: If ``cloud_mask`` is set and a patch of the split has no sidecar.
        """
        sensors = [spec.sensor for spec in self.select_band_specs(bands)]
        if not sensors:
            raise ValueError("PASTIS series need at least one band.")
        primary = "s2" if "s2" in sensors else sensors[0]
        if cloud_mask and primary != "s2":
            raise ValueError("PASTIS cloud masks follow the Sentinel-2 schedule; select S2 bands.")
        dataset = super().get_dataset(split, partition=partition, bands=bands)
        if not isinstance(dataset, GeoBenchv2):
            raise TypeError("PASTIS series require the GeoBench V2 adapter.")
        series = _SeriesDataset(dataset, primary, CLOUD_MASK_ROOT if cloud_mask else None)
        if cloud_mask:
            missing = [
                i for i in series.patch_ids() if not (CLOUD_MASK_ROOT / f"{i}.npz").is_file()
            ]
            if missing:
                raise FileNotFoundError(
                    f"{len(missing)} of {len(series)} PASTIS {split} patches have no cloud-mask "
                    f"sidecar in {CLOUD_MASK_ROOT} (first: {missing[:5]}); create them with "
                    "scripts/pastis_cloud_masks.py."
                )
        return series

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
