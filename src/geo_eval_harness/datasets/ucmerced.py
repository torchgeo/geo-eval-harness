# Copyright (c) TorchGeo Contributors. All rights reserved.
# Licensed under the MIT License.

"""UC Merced Land Use classification via torchgeo."""

from collections.abc import Callable
from typing import ClassVar

import numpy as np
from torch.utils.data import Dataset
from torchgeo.datasets import UCMerced as TGUCMerced
from torchgeo.datasets.utils import Sample

from ._labels import image_folder_labels
from ._transforms import select_bands
from .base import BandSpec, BenchDataset, aerial_rgb_bands


class UCMerced(BenchDataset):
    """UC Merced's 2,100 RGB scenes and published 60/20/20 split."""

    name = "ucmerced"
    data_dir = "ucmerced"
    task = "classification"
    num_classes = 21
    class_names: ClassVar[tuple[str, ...]] = (
        "agricultural",
        "airplane",
        "baseballdiamond",
        "beach",
        "buildings",
        "chaparral",
        "denseresidential",
        "forest",
        "freeway",
        "golfcourse",
        "harbor",
        "intersection",
        "mediumresidential",
        "mobilehomepark",
        "overpass",
        "parkinglot",
        "river",
        "runway",
        "sparseresidential",
        "storagetanks",
        "tenniscourt",
    )
    rgb_bands: ClassVar[list[str]] = ["red", "green", "blue"]
    split_sizes: ClassVar[dict[str, int]] = {"train": 1260, "val": 420, "test": 420}

    # Train-split statistics in raw 0-255 units from scripts/compute_band_statistics.py.
    bands: ClassVar[list[BandSpec]] = aerial_rgb_bands(
        mean=(122.6146, 124.0959, 114.2279), std=(55.8084, 51.7905, 50.0025)
    )

    def get_dataset(
        self,
        split: str,
        *,
        partition: str = "default",
        bands: tuple[str, ...] | None = None,
        transform: Callable[[Sample], Sample] | None = None,
    ) -> Dataset:
        """Return a torchgeo split with requested bands selected before transforms."""
        del partition
        split = self.check_split(split)
        transform = select_bands(self.band_indices(bands), len(self.bands), transform)
        return TGUCMerced(root=str(self.data_root()), split=split, transforms=transform)

    def split_labels(self, dataset: Dataset) -> np.ndarray:
        """Return the class index of every sample in the split's folder listing."""
        return image_folder_labels(dataset)
