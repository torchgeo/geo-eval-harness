"""BioMassters above-ground biomass regression from monthly Sentinel-1 and Sentinel-2 series.

The wrapper reads the official BioMassters release under ``data/biomassters``. The release is not
downloaded by the harness; every statement below about its layout comes from the challenge
documentation and must be checked against the files on the first real download:

* ``train_features/`` and ``test_features/`` hold one GeoTIFF per chip, satellite, and month,
  named ``{chip_id}_{S1|S2}_{MM}.tif``. ``MM`` counts months of the chip's year from ``00``
  (September) to ``11`` (August). A month without an acquisition has no file.
* ``S2`` files hold 11 bands in this order: B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12, and the
  Sentinel Hub cloud probability ``CLP`` in percent (0-100) with 255 for no data.
* ``S1`` files hold 4 bands in dB in this order: VV ascending, VH ascending, VV descending, VH
  descending, with -9999 for no data.
* ``train_agbm/`` and ``test_agbm/`` hold one float32 GeoTIFF per chip, ``{chip_id}_agbm.tif``,
  with above-ground biomass in Mg/ha; pixels equal to the file's nodata value are nodata.
* All rasters are 256 x 256 pixels at 10 m. The release gives no acquisition year.

Values that contradict these assumptions (an unknown ``CLP`` value, a wrong band count or raster
size) raise instead of being read silently. The band statistics in :attr:`BioMassters.bands` are
provisional placeholders until they are computed on the training split with
``scripts/compute_band_statistics.py``.
"""

import calendar
from dataclasses import dataclass
from datetime import date
from functools import cached_property
from pathlib import Path
from typing import Any, ClassVar, override

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset

from ..temporal.series import TemporalSeries
from .base import BandSpec, BenchDataset
from .label_subset import label_subset_indices, read_label_subset, write_label_subset

#: Monthly frames per chip; frame ``t`` is file month ``t``.
MONTHS = 12
#: Calendar month of file month ``00``.
FIRST_MONTH = 9
#: Raster side in pixels.
CHIP_SIZE = 256
#: Bands per file of each satellite; S2's last band is ``CLP``.
FILE_BANDS = {"S2": 11, "S1": 4}
#: ``CLP`` value of pixels without data.
CLP_NODATA = 255
#: S1 value of pixels without data.
S1_NODATA = -9999.0
#: A pixel is cloudy when its ``CLP`` exceeds this percentage (the s2cloudless default of 0.4).
CLOUD_PROBABILITY_THRESHOLD = 40
#: Fraction of the official training chips held out for validation, and its permutation seed.
VAL_FRACTION = 0.1
VAL_SEED = 0
#: Index file, under the data root, recording the validation chips as positions in the sorted
#: official training chip ids.
VAL_INDEX_FILE = "val_indices_seed0.txt"
#: Non-leap reference year of the mid-month day of year; the release gives no year.
_REFERENCE_YEAR = 2001
_SATELLITES = {"s2": "S2", "s1_asc": "S1", "s1_desc": "S1"}


def month_doy(month: int) -> int:
    """Return the middle day of year of file month ``month`` (0 is September)."""
    calendar_month = (FIRST_MONTH - 1 + month) % 12 + 1
    first = date(_REFERENCE_YEAR, calendar_month, 1)
    return first.timetuple().tm_yday + calendar.monthrange(_REFERENCE_YEAR, calendar_month)[1] // 2


def _read(path: Path, indexes: list[int], expected_bands: int) -> np.ndarray:
    """Read 1-based ``indexes`` of a raster as float32 ``(len(indexes), H, W)``."""
    with rasterio.open(path) as source:
        if source.count != expected_bands or (source.height, source.width) != (
            CHIP_SIZE,
            CHIP_SIZE,
        ):
            raise ValueError(
                f"{path} has {source.count} bands of {source.height}x{source.width}; expected "
                f"{expected_bands} bands of {CHIP_SIZE}x{CHIP_SIZE}."
            )
        return source.read(indexes).astype(np.float32)


@dataclass(frozen=True)
class _Satellite:
    """The channels one satellite contributes to a frame.

    Attributes:
        name: File tag, ``"S2"`` or ``"S1"``.
        channels: Positions of its bands among the selected bands.
        indexes: Their 1-based band indexes in the file.
    """

    name: str
    channels: list[int]
    indexes: list[int]


class _ChipSeries(Dataset[TemporalSeries]):
    """Yield each chip as a :class:`TemporalSeries` of its 12 months with its biomass target.

    Args:
        features: Directory of the chip feature rasters.
        targets: Directory of the chip biomass rasters.
        chips: Chip ids, in dataset order.
        satellites: Satellites of the selected bands.
        num_channels: Number of selected bands.
        cloud_mask: Attach ``pixel_valid`` from ``CLP`` and the no-data values.
    """

    def __init__(  # noqa: PLR0913 -- directories, chips, band plan, and masking are independent
        self,
        features: Path,
        targets: Path,
        chips: list[str],
        satellites: list[_Satellite],
        num_channels: int,
        *,
        cloud_mask: bool,
    ) -> None:
        self.features = features
        self.targets = targets
        self.chips = chips
        self.satellites = satellites
        self.num_channels = num_channels
        self.cloud_mask = cloud_mask

    def __len__(self) -> int:
        return len(self.chips)

    def _frame(self, chip: str, month: int) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Return the frame, no-data pixels, and cloudy pixels of one month, or ``None``.

        A month is missing unless every selected satellite has a file with some data.
        """
        frame = np.zeros((self.num_channels, CHIP_SIZE, CHIP_SIZE), dtype=np.float32)
        nodata = np.zeros((CHIP_SIZE, CHIP_SIZE), dtype=bool)
        cloudy = np.zeros((CHIP_SIZE, CHIP_SIZE), dtype=bool)
        for satellite in self.satellites:
            path = self.features / f"{chip}_{satellite.name}_{month:02d}.tif"
            if not path.is_file():
                return None
            if satellite.name == "S2":
                values = _read(path, [*satellite.indexes, FILE_BANDS["S2"]], FILE_BANDS["S2"])
                values, clp = values[:-1], values[-1]
                unknown = (clp > 100) & (clp != CLP_NODATA)
                if unknown.any():
                    raise ValueError(
                        f"{path} has CLP values outside 0-100 and {CLP_NODATA}: "
                        f"{np.unique(clp[unknown])[:5]}"
                    )
                missing = clp == CLP_NODATA
                cloudy |= clp > CLOUD_PROBABILITY_THRESHOLD
            else:
                values = _read(path, satellite.indexes, FILE_BANDS["S1"])
                missing = (values == S1_NODATA).any(axis=0)
            if missing.all():
                return None
            frame[satellite.channels] = np.where(missing, 0.0, values)
            nodata |= missing
        return frame, nodata, cloudy

    def _target(self, chip: str) -> torch.Tensor:
        """Return the ``(H, W)`` float32 biomass target with NaN for no data."""
        path = self.targets / f"{chip}_agbm.tif"
        with rasterio.open(path) as source:
            target = source.read(1).astype(np.float32)
            if source.nodata is not None:
                target[target == source.nodata] = np.nan
        if target.shape != (CHIP_SIZE, CHIP_SIZE):
            raise ValueError(f"{path} is {target.shape}; expected {CHIP_SIZE}x{CHIP_SIZE}.")
        target[~np.isfinite(target)] = np.nan
        return torch.from_numpy(target)

    @override
    def __getitem__(self, index: int) -> TemporalSeries:
        chip = self.chips[index]
        frames = np.zeros((MONTHS, self.num_channels, CHIP_SIZE, CHIP_SIZE), dtype=np.float32)
        frame_valid = np.zeros(MONTHS, dtype=bool)
        pixel_valid = np.zeros((MONTHS, CHIP_SIZE, CHIP_SIZE), dtype=bool)
        for month in range(MONTHS):
            read = self._frame(chip, month)
            if read is None:
                continue
            frames[month], nodata, cloudy = read
            frame_valid[month] = True
            pixel_valid[month] = ~nodata & ~cloudy
        return TemporalSeries(
            frames=torch.from_numpy(frames),
            doy=torch.tensor([month_doy(month) for month in range(MONTHS)], dtype=torch.long),
            year=torch.zeros(MONTHS, dtype=torch.long),
            frame_valid=torch.from_numpy(frame_valid),
            mask=self._target(chip),
            pixel_valid=torch.from_numpy(pixel_valid) if self.cloud_mask else None,
        )


class BioMassters(BenchDataset):
    """Above-ground biomass (Mg/ha) per 10 m pixel of Finnish forest chips (dense regression).

    Each sample is a series of 12 monthly frames, September to August, of the selected
    Sentinel-2 L2A and Sentinel-1 bands, and a 256 x 256 biomass target with NaN for no data. A
    month is valid only when every selected satellite has data for it; missing months are zero
    frames with ``frame_valid`` False. Frames carry the middle day of their month and year 0, as
    the release gives no acquisition year. No-data pixels of a valid frame are zero.

    The S2 cloud probability band is never an input channel. With ``cloud_mask``,
    ``pixel_valid`` is False where it exceeds :data:`CLOUD_PROBABILITY_THRESHOLD` percent or a
    selected satellite has no data, and on missing months.

    Splits are the official train and test chips. Validation is a fixed 10 % of the official
    training chips, drawn with a seed-0 permutation of their sorted ids, and recorded in
    :data:`VAL_INDEX_FILE` under the data root on first use; training keeps the rest.
    Source: The BioMassters challenge release (DrivenData), mirrored at
    https://huggingface.co/datasets/nascetti-a/BioMassters (CC-BY-4.0).
    """

    name = "biomassters"
    data_dir = "biomassters"
    task = "regression"
    num_classes = 1
    supports_series = True
    supports_cloud_mask = True
    rgb_bands: ClassVar[list[str]] = ["b04", "b03", "b02"]
    split_sizes: ClassVar[dict[str, int]] = {"train": 7820, "val": 869, "test": 2773}

    # Declared in file order within each satellite. Statistics are provisional placeholders.
    # fmt: off
    bands: ClassVar[list[BandSpec]] = [
        BandSpec("s2", "b02", "B2", mean=400.0, std=400.0, min=0, max=20000, wavelength_um=0.49),
        BandSpec("s2", "b03", "B3", mean=600.0, std=400.0, min=0, max=20000, wavelength_um=0.56),
        BandSpec("s2", "b04", "B4", mean=500.0, std=450.0, min=0, max=20000, wavelength_um=0.665),
        BandSpec("s2", "b05", "B5", mean=1000.0, std=500.0, min=0, max=20000, wavelength_um=0.705),
        BandSpec("s2", "b06", "B6", mean=2000.0, std=800.0, min=0, max=20000, wavelength_um=0.74),
        BandSpec("s2", "b07", "B7", mean=2300.0, std=900.0, min=0, max=20000, wavelength_um=0.783),
        BandSpec("s2", "b08", "B8", mean=2400.0, std=950.0, min=0, max=20000, wavelength_um=0.842),
        BandSpec("s2", "b8a", "B8A", mean=2600.0, std=1000.0, min=0, max=20000, wavelength_um=0.865),
        BandSpec("s2", "b11", "B11", mean=1300.0, std=600.0, min=0, max=20000, wavelength_um=1.61),
        BandSpec("s2", "b12", "B12", mean=700.0, std=450.0, min=0, max=20000, wavelength_um=2.19),
        BandSpec("s1_asc", "vv_asc", "VV_asc", mean=-10.0, std=4.0, min=-50, max=30, unit="db"),
        BandSpec("s1_asc", "vh_asc", "VH_asc", mean=-17.0, std=4.0, min=-50, max=30, unit="db"),
        BandSpec("s1_desc", "vv_desc", "VV_desc", mean=-10.0, std=4.0, min=-50, max=30, unit="db"),
        BandSpec("s1_desc", "vh_desc", "VH_desc", mean=-17.0, std=4.0, min=-50, max=30, unit="db"),
    ]
    # fmt: on

    @override
    def get_dataset(self, split: str, **_kwargs: object) -> Dataset[Any]:
        """Reject image runs; BioMassters is evaluated with temporal runs.

        Raises:
            ValueError: Always.
        """
        raise ValueError(
            f"BioMassters {split!r} holds series regression samples; evaluate it with a temporal "
            "section."
        )

    @cached_property
    def _official_chips(self) -> dict[str, list[str]]:
        """Return the sorted chip ids of the official train and test splits."""
        root = self.data_root()
        chips = {}
        for split in ("train", "test"):
            directory = root / f"{split}_agbm"
            if not directory.is_dir():
                raise FileNotFoundError(f"BioMassters {split} targets not found at {directory}")
            chips[split] = sorted(
                p.name.removesuffix("_agbm.tif") for p in directory.glob("*_agbm.tif")
            )
            if not chips[split]:
                raise FileNotFoundError(f"No *_agbm.tif targets in {directory}")
        return chips

    def validation_indices(self) -> np.ndarray:
        """Return the validation chips as sorted positions in the official training chips.

        The indices are recorded in :data:`VAL_INDEX_FILE` on first use and checked afterwards.

        Raises:
            ValueError: If the recorded indices differ, which means the training chips changed.
        """
        indices = label_subset_indices(len(self._official_chips["train"]), VAL_FRACTION, VAL_SEED)
        path = self.data_root() / VAL_INDEX_FILE
        if not path.exists():
            write_label_subset(path, indices)
        elif not np.array_equal(read_label_subset(path), indices):
            raise ValueError(f"{path} records other validation chips; the training chips changed.")
        return indices

    def split_chips(self, split: str) -> list[str]:
        """Return the chip ids of ``split`` (``train``, ``val``, or ``test``), sorted."""
        if split == "test":
            return self._official_chips["test"]
        if split not in ("train", "val"):
            raise ValueError(f"Unknown BioMassters split {split!r}")
        official = self._official_chips["train"]
        held_out = set(self.validation_indices().tolist())
        return [chip for i, chip in enumerate(official) if (i in held_out) == (split == "val")]

    @override
    def get_series_dataset(
        self,
        split: str,
        *,
        bands: tuple[str, ...] | None = None,
        partition: str = "default",
        cloud_mask: bool = False,
    ) -> Dataset[TemporalSeries]:
        """Return each chip of ``split`` as a :class:`TemporalSeries` with its biomass target.

        Channels follow the order of ``bands``.

        Raises:
            ValueError: If no band is selected, ``partition`` is not ``default``, or
                ``cloud_mask`` is set without an S2 band.
            FileNotFoundError: If the split's targets are missing.
        """
        specs = self.select_band_specs(bands)
        if not specs:
            raise ValueError("BioMassters series need at least one band.")
        if partition != "default":
            raise ValueError(f"BioMassters supports only the default partition, got {partition!r}.")
        file_order: dict[str, list[str]] = {}
        for spec in self.bands:
            file_order.setdefault(_SATELLITES[spec.sensor], []).append(spec.name)
        satellites: dict[str, _Satellite] = {}
        for channel, spec in enumerate(specs):
            name = _SATELLITES[spec.sensor]
            satellite = satellites.setdefault(name, _Satellite(name, [], []))
            satellite.channels.append(channel)
            satellite.indexes.append(file_order[name].index(spec.name) + 1)
        if cloud_mask and "S2" not in satellites:
            raise ValueError("BioMassters cloud masks come from the S2 CLP band; select S2 bands.")
        official = "test" if split == "test" else "train"
        root = self.data_root()
        return _ChipSeries(
            root / f"{official}_features",
            root / f"{official}_agbm",
            self.split_chips(split),
            list(satellites.values()),
            len(specs),
            cloud_mask=cloud_mask,
        )
