"""NWPU-RESISC45 aerial scene classification via torchgeo."""

from collections.abc import Callable
from typing import ClassVar

import numpy as np
from torch.utils.data import Dataset
from torchgeo.datasets import RESISC45 as TGRESISC45

from ._labels import image_folder_labels
from ._transforms import select_bands
from .base import BandSpec, BenchDataset, aerial_rgb_bands


class RESISC45(BenchDataset):
    """Aerial scene classification, 45 classes, via torchgeo.

    31,500 RGB images at 256x256, with 700 images per class.

    Northwestern Polytechnical University sourced them from Google Earth.

    Uses torchgeo's 60/20/20 split: 18,900 train, 6,300 validation, and 6,300 test.

    8-bit imagery has no per-image geolocation, scale, or radiometric calibration.

    Wavelengths are nominal visible-light centers, not measured sensor responses.

    Images span 0.2--30 m/px; the ``aerial`` tag's 1 m GSD is only an approximation.

    This lets resolution-aware models accept them as RGB aerial imagery.
    """

    name = "resisc45"
    data_dir = "resisc45"
    task = "classification"
    num_classes = 45
    class_names: ClassVar[tuple[str, ...]] = (
        "airplane",
        "airport",
        "baseball_diamond",
        "basketball_court",
        "beach",
        "bridge",
        "chaparral",
        "church",
        "circular_farmland",
        "cloud",
        "commercial_area",
        "dense_residential",
        "desert",
        "forest",
        "freeway",
        "golf_course",
        "ground_track_field",
        "harbor",
        "industrial_area",
        "intersection",
        "island",
        "lake",
        "meadow",
        "medium_residential",
        "mobile_home_park",
        "mountain",
        "overpass",
        "palace",
        "parking_lot",
        "railway",
        "railway_station",
        "rectangular_farmland",
        "river",
        "roundabout",
        "runway",
        "sea_ice",
        "ship",
        "snowberg",
        "sparse_residential",
        "stadium",
        "storage_tank",
        "tennis_court",
        "terrace",
        "thermal_power_station",
        "wetland",
    )
    rgb_bands: ClassVar[list[str]] = ["red", "green", "blue"]
    split_sizes: ClassVar[dict[str, int]] = {"train": 18900, "val": 6300, "test": 6300}

    # Train-split statistics in raw 0-255 units; see scripts/compute_band_statistics.py.
    # ``source_name`` identifies the RGB channel, not a band key in the JPEG.
    bands: ClassVar[list[BandSpec]] = aerial_rgb_bands(
        mean=(93.8939, 97.1123, 87.5678), std=(51.8492, 47.2366, 47.0631)
    )

    def get_dataset(
        self,
        split: str,
        *,
        partition: str = "default",
        bands: tuple[str, ...] | None = None,
        transform: Callable | None = None,
    ) -> Dataset:
        """Return the wrapped torchgeo dataset for the split.

        Select bands before transforms so unused RGB channels are not resized.
        """
        del partition
        split = self.check_split(split)
        transform = select_bands(self.band_indices(bands), len(self.bands), transform)
        return TGRESISC45(
            root=str(self.data_root()),
            split=split,
            transforms=transform,
        )

    def split_labels(self, dataset: Dataset) -> np.ndarray:
        """Return the class index of every sample in the split's folder listing."""
        return image_folder_labels(dataset)
