"""AID aerial scene classification, rehosted on Hugging Face."""

from collections.abc import Callable
from os import PathLike
from pathlib import Path
from typing import ClassVar

import numpy as np
from torch.utils.data import Dataset
from torchgeo.datasets import NonGeoClassificationDataset
from torchgeo.datasets.utils import Sample

from ._labels import image_folder_labels
from ._transforms import select_bands
from .base import BandSpec, BenchDataset, aerial_rgb_bands


class AID(BenchDataset):
    """Aerial scene classification (30 classes), from Xia et al. 2017.

    10,000 RGB images at 600x600 from Google Earth. No official split is
    published; ``geo-eval-harness download aid`` fetches a deterministic
    60/20/20 stratified split from ``scripts/generate_aid_splits.py``.
    Source: https://huggingface.co/datasets/isaaccorley/aid. License is
    unspecified upstream.
    """

    name = "aid"
    data_dir = "aid"
    task = "classification"
    num_classes = 30
    class_names: ClassVar[tuple[str, ...]] = (
        "Airport",
        "BareLand",
        "BaseballField",
        "Beach",
        "Bridge",
        "Center",
        "Church",
        "Commercial",
        "DenseResidential",
        "Desert",
        "Farmland",
        "Forest",
        "Industrial",
        "Meadow",
        "MediumResidential",
        "Mountain",
        "Park",
        "Parking",
        "Playground",
        "Pond",
        "Port",
        "RailwayStation",
        "Resort",
        "River",
        "School",
        "SparseResidential",
        "Square",
        "Stadium",
        "StorageTanks",
        "Viaduct",
    )
    rgb_bands: ClassVar[list[str]] = ["red", "green", "blue"]
    split_sizes: ClassVar[dict[str, int]] = {"train": 6000, "val": 2000, "test": 2000}

    bands: ClassVar[list[BandSpec]] = aerial_rgb_bands(
        mean=(101.4244, 104.4073, 93.9458), std=(55.2443, 49.5928, 48.9376)
    )

    directory = "AID"

    def get_dataset(
        self,
        split: str,
        *,
        partition: str = "default",
        bands: tuple[str, ...] | None = None,
        transform: Callable[[Sample], Sample] | None = None,
    ) -> NonGeoClassificationDataset:
        """Return the split as a ``NonGeoClassificationDataset``."""
        del partition
        self.check_split(split)
        transform = select_bands(self.band_indices(bands), len(self.bands), transform)
        root = self.data_root()
        split_file = root / f"aid-{split}.txt"
        if not split_file.is_file():
            raise FileNotFoundError(f"AID split file not found: {split_file}")
        valid_names = set(split_file.read_text().split())

        def is_valid_file(path: str | PathLike[str]) -> bool:
            return Path(path).name in valid_names

        return NonGeoClassificationDataset(
            root=str(root / self.directory), transforms=transform, is_valid_file=is_valid_file
        )

    def split_labels(self, dataset: Dataset) -> np.ndarray:
        """Return the class index of every sample in the split's folder listing."""
        return image_folder_labels(dataset)
