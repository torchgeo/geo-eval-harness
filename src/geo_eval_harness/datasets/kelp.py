"""Giant kelp canopy segmentation along the Santa Barbara Channel, California.

Source: https://huggingface.co/datasets/2imi9/kelpcheck-benchmark (CC BY 4.0), built by
https://github.com/2imi9/kelpcheck. It contains modified Copernicus Sentinel data, Kelpwatch canopy
labels (Bell, Cavanaugh, and Siegel; CC BY 4.0), and hand labels made on USDA NAIP aerial photos
(public domain).

Splits are by place: train, val, and the same-coast test are separate 990 m blocks of one stretch
of coast, and the new-coast tests are two other stretches.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar, Self, override

import numpy as np
import torch
from torch.utils.data import Dataset

from .base import IGNORE_INDEX, BandSpec, BenchDataset

NUM_PERIODS = 3


class KelpSameCoast(BenchDataset, Dataset[dict[str, torch.Tensor]]):
    """Kelp canopy segmentation (0 none, 1 kelp), tested on held-out blocks of the training coast.

    Windows of 128x128 px at 10 m with three 30-day Sentinel-2 L2A mosaics from 1 April. Each
    window is labeled inside its own 990 m block, only where kelp habitat is known. Labels are
    Kelpwatch's April to June canopy (CC BY 4.0) in 30 m cells: kelp at 20% cover or more, none at
    0%. Cover in between and pixels outside the cells are 255, which the segmentation probe ignores.
    Train, val, and this test split are separate blocks of one coast, 2016 to 2024.

    :class:`KelpNewCoasts` and :class:`KelpNewCoastsNAIP` keep the same train and val splits and
    test on two other coasts, against Kelpwatch and against hand labels on aerial photos.

    Samples hold the periods chosen by ``time_steps``: ``None`` or 1 returns the first period as
    ``(C, H, W)``; ``T > 1`` returns ``T`` evenly spaced periods as ``(T, C, H, W)``. The labels
    describe the whole quarter, so use ``time_steps=3``. A value of 0 in every band is no data.

    Args:
        paths: Optional paths of a split's ``(N, 3, 12, 128, 128)`` uint16 images and its
            ``(N, 128, 128)`` uint8 masks.
        rows: Optional windows to expose, as rows of both arrays.
        band_indices: Optional channel indices into ``bands`` to read.
        periods: Optional 0-based periods to load per window.
        transform: Optional callable applied to each sample dict.
    """

    name = "kelp-same-coast"
    data_dir = "kelp"
    task = "segmentation"
    num_classes = 2
    rgb_bands: ClassVar[list[str]] = ["b04", "b03", "b02"]
    split_sizes: ClassVar[dict[str, int]] = {"train": 304, "val": 44, "test": 54}

    #: The test windows' ``split`` in ``windows.csv``, and the stem of their mask file.
    test_split: ClassVar[str] = "test_same_coast"
    test_mask: ClassVar[str] = "test_same_coast_mask"

    # Ordered as stored. Statistics over the three periods of the train split.
    # fmt: off
    bands: ClassVar[list[BandSpec]] = [
        BandSpec("s2", "b02", "B02", mean=771.6, std=1189.77, min=0, max=10400, wavelength_um=0.49),
        BandSpec("s2", "b03", "B03", mean=820.9, std=1110.8, min=0, max=9632, wavelength_um=0.56),
        BandSpec("s2", "b04", "B04", mean=780.45, std=1108.54, min=0, max=9376, wavelength_um=0.665),
        BandSpec("s2", "b08", "B08", mean=1101.83, std=1372.33, min=0, max=9040, wavelength_um=0.842),
        BandSpec("s2", "b05", "B05", mean=893.99, std=1161.39, min=0, max=9364, wavelength_um=0.705),
        BandSpec("s2", "b06", "B06", mean=1009.62, std=1245.0, min=0, max=8991, wavelength_um=0.74),
        BandSpec("s2", "b07", "B07", mean=1061.35, std=1296.75, min=0, max=8856, wavelength_um=0.783),
        BandSpec("s2", "b8a", "B8A", mean=1105.06, std=1360.36, min=0, max=8713, wavelength_um=0.865),
        BandSpec("s2", "b11", "B11", mean=1001.71, std=1220.81, min=0, max=6274, wavelength_um=1.61),
        BandSpec("s2", "b12", "B12", mean=764.12, std=871.55, min=0, max=5524, wavelength_um=2.19),
        BandSpec("s2", "b01", "B01", mean=769.42, std=1284.81, min=0, max=11169, wavelength_um=0.443),
        BandSpec("s2", "b09", "B09", mean=1112.63, std=1480.95, min=0, max=8999, wavelength_um=0.945),
    ]
    # fmt: on

    def __init__(
        self,
        paths: tuple[Path, Path] | None = None,
        rows: list[int] | None = None,
        *,
        band_indices: list[int] | None = None,
        periods: list[int] | None = None,
        transform: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        """Expose *rows* of the images and masks stored at *paths*."""
        self.paths = paths
        self.rows = [] if rows is None else rows
        self.channels = list(range(len(self.bands))) if band_indices is None else band_indices
        self.periods = [0] if periods is None else periods
        self.transform = transform
        self._arrays: dict[str, np.ndarray] = {}

    @override
    def __getstate__(self) -> dict[str, Any]:
        """Drop open memory maps so workers reopen them instead of copying the split."""
        return {**self.__dict__, "_arrays": {}}

    def _array(self, kind: str) -> np.ndarray:
        if kind not in self._arrays:
            if self.paths is None:
                raise IndexError("This kelp dataset instance holds no split.")
            self._arrays[kind] = np.load(self.paths[kind == "mask"], mmap_mode="r")
        return self._arrays[kind]

    def __len__(self) -> int:
        """Return the number of windows."""
        return len(self.rows)

    @override
    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """Return ``image`` (float32, raw values) and ``mask`` (int64 HW, 255 = ignored)."""
        row = self.rows[index]
        image = self._array("image")[row][self.periods][:, self.channels].astype(np.float32)
        sample = {
            "image": torch.from_numpy(image[0] if len(self.periods) == 1 else image),
            "mask": torch.from_numpy(self._array("mask")[row].astype(np.int64)),
        }
        return sample if self.transform is None else self.transform(sample)

    @classmethod
    def split_rows(cls, split: str, masks: Path) -> list[int]:
        """Return the rows of *masks* that belong to *split*: every window."""
        del split
        return list(range(len(np.load(masks, mmap_mode="r"))))

    @override
    def get_dataset(
        self,
        split: str,
        *,
        partition: str = "default",
        bands: tuple[str, ...] | None = None,
        transform: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        time_steps: int | None = None,
    ) -> Self:
        """Return a new instance holding *split*, with *time_steps* evenly spaced periods."""
        del partition
        self.check_split(split)
        steps = 1 if time_steps is None else int(time_steps)
        if not 1 <= steps <= NUM_PERIODS:
            raise ValueError(
                f"{self.name} time_steps must be between 1 and {NUM_PERIODS}, got {time_steps}."
            )
        stem, mask = (
            (self.test_split, self.test_mask) if split == "test" else (split, f"{split}_mask")
        )
        images, masks = self.data_root() / f"{stem}_s2.npy", self.data_root() / f"{mask}.npy"
        for path in (images, masks):
            if not path.is_file():
                raise FileNotFoundError(f"Kelp split not found: {path}")
        return type(self)(
            (images, masks),
            self.split_rows(split, masks),
            band_indices=self.band_indices(bands),
            periods=[i * NUM_PERIODS // steps for i in range(steps)],
            transform=transform,
        )


class KelpNewCoasts(KelpSameCoast):
    """:class:`KelpSameCoast` tested on two other coasts in 2020, 2022, and 2024."""

    name = "kelp-new-coasts"
    split_sizes: ClassVar[dict[str, int]] = {"train": 304, "val": 44, "test": 318}
    test_split: ClassVar[str] = "test_new_coasts"
    test_mask: ClassVar[str] = "test_new_coasts_mask"


class KelpNewCoastsNAIP(KelpSameCoast):
    """:class:`KelpNewCoasts` scored against hand labels on 0.6 m NAIP aerial photos.

    The labels are a plain random sample of 500 cell-years of 30 m, of which 341 are clearly kelp
    or none; the rest, and every pixel outside the sample, are 255. A cell is kelp if the labeler
    marked kelp on 20% of it or more and near infrared shows floating kelp on 20% or more. The test
    split is the windows that hold a clear cell. Train and val labels stay Kelpwatch's.
    """

    name = "kelp-new-coasts-naip"
    split_sizes: ClassVar[dict[str, int]] = {"train": 304, "val": 44, "test": 150}
    test_split: ClassVar[str] = "test_new_coasts"
    test_mask: ClassVar[str] = "test_new_coasts_naip_mask"

    @override
    @classmethod
    def split_rows(cls, split: str, masks: Path) -> list[int]:
        """Return the rows of *masks* that belong to *split*; a test window needs a label."""
        rows = super().split_rows(split, masks)
        if split != "test":
            return rows
        labels = np.load(masks, mmap_mode="r")
        return [row for row in rows if (labels[row] != IGNORE_INDEX).any()]
