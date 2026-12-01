"""EuroSAT land-use classification from paired Sentinel-1 patches."""

from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar, cast, override

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset
from torchgeo.datasets import EuroSAT as TGEuroSAT
from torchgeo.datasets import EuroSATSpatial as TGEuroSATSpatial
from torchgeo.datasets.utils import Sample

from .base import BandSpec, BenchDataset
from .eurosat import EuroSAT


class _EuroSATSARSplit(Dataset[Sample]):
    """Read the selected polarizations from the GeoTIFFs assigned to one split."""

    def __init__(
        self,
        samples: list[tuple[Path, int]],
        band_indices: list[int],
        transform: Callable[[Sample], Sample] | None,
    ) -> None:
        self.samples = samples
        self.band_indices = band_indices
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    @override
    def __getitem__(self, index: int) -> Sample:
        path, label = self.samples[index]
        with rasterio.open(path) as src:
            image = torch.from_numpy(src.read(self.band_indices, out_dtype="float32"))
        sample = {"image": image, "label": torch.tensor(label)}
        return self.transform(sample) if self.transform is not None else sample


class EuroSATSAR(BenchDataset):
    """Sentinel-1 VV/VH backscatter in dB for the 27,000 EuroSAT scenes.

    Scene IDs, class indices and train/val/test assignments match :class:`EuroSAT`.
    """

    name = "eurosat-sar"
    data_dir = "eurosat-sar/EuroSAT-SAR"
    task = "classification"
    class_names = EuroSAT.class_names
    num_classes = len(class_names)
    split_sizes = EuroSAT.split_sizes
    _split_filenames: ClassVar[dict[str, str]] = TGEuroSAT.split_filenames
    rgb_bands: ClassVar[list[str]] = ["vv", "vh"]

    # Native-resolution pixels from the EuroSAT training split.
    # fmt: off
    bands: ClassVar[list[BandSpec]] = [
        BandSpec("s1", "vv", "VV", mean=-11.6803, std=6.1345, min=-57.8512, max=40.1689, unit="db"),
        BandSpec("s1", "vh", "VH", mean=-18.5612, std=6.3046, min=-96.4256, max=27.5352, unit="db"),
    ]
    # fmt: on

    @override
    def get_dataset(
        self,
        split: str,
        *,
        partition: str = "default",
        bands: tuple[str, ...] | None = None,
        transform: Callable[[Sample], Sample] | None = None,
    ) -> Dataset[Sample]:
        """Load the named EuroSAT split with bands in the requested order."""
        if partition != "default":
            raise ValueError(f"{self.name} supports only the default partition")
        self.check_split(split)
        band_indices = [index + 1 for index in self.band_indices(bands)]
        root = self.data_root()
        samples = []
        for filename in (root / self._split_filenames[split]).read_text().splitlines():
            class_name = filename.split("_", 1)[0]
            path = root / class_name / Path(filename).with_suffix(".tif")
            if not path.is_file():
                raise FileNotFoundError(f"Missing {path}")
            samples.append((path, self.class_names.index(class_name)))
        return _EuroSATSARSplit(samples, band_indices, transform)

    @override
    def split_labels(self, dataset: Dataset[Any]) -> np.ndarray:
        """Return the class index of every scene in the split file's order."""
        samples = cast(_EuroSATSARSplit, dataset).samples
        return np.array([label for _, label in samples], dtype=np.int64)


class EuroSATSARSpatial(EuroSATSAR):
    """EuroSAT-SAR with the longitude-based splits of :class:`EuroSATSpatial`."""

    name = "eurosat-sar-spatial"
    _split_filenames = TGEuroSATSpatial.split_filenames

    # Native-resolution pixels from the EuroSAT spatial training split.
    # fmt: off
    bands: ClassVar[list[BandSpec]] = [
        BandSpec("s1", "vv", "VV", mean=-11.2370, std=5.5638, min=-60.7952, max=38.9968, unit="db"),
        BandSpec("s1", "vh", "VH", mean=-18.0468, std=5.6349, min=-89.9167, max=29.7189, unit="db"),
    ]
    # fmt: on
