# Copyright (c) TorchGeo Contributors. All rights reserved.
# Licensed under the MIT License.

"""Official DFC2025 Track I SAR-only semantic segmentation."""

from collections.abc import Callable, Iterable
from dataclasses import replace
from pathlib import Path
from typing import ClassVar, override

import numpy as np
from torch.utils.data import Dataset
from torchgeo.datasets.utils import Sample

from ._tile_pairs import UInt8TilePairs
from ._transforms import select_bands
from .base import IGNORE_INDEX, BandSpec, BenchDataset


class OpenEarthMapSAR(BenchDataset):
    """Eight-class SAR benchmark with native zero ignored in both loss and metrics."""

    name = "openearthmap-sar"
    data_dir = "openearthmap-sar"
    task = "segmentation"
    num_classes = 8
    rgb_bands: ClassVar[list[str]] = ["sar"]
    split_sizes: ClassVar[dict[str, int]] = {"train": 4333, "val": 210, "test": 490}
    split_prefixes: ClassVar[dict[str, str]] = {
        "train": "TrainArea",
        "val": "ValArea",
        "test": "TestArea",
    }
    raster_size: ClassVar[int] = 1024
    bands: ClassVar[list[BandSpec]] = [
        BandSpec(
            "sar", "sar", "sar", mean=49.4892, std=34.9148, min=0, max=255, wavelength_um=None
        ),
    ]

    #: Opt-in aliases for models that only accept Sentinel-1 polarizations. ``--bands vv``
    #: (or ``vv,vh``) feeds the single SAR channel under that name (same pixels and statistics).
    #: The polarization of the source data is not declared, so this is an adapter for comparison,
    #: not a physical match.
    band_aliases: ClassVar[tuple[str, ...]] = ("vv", "vh")

    @classmethod
    @override
    def select_band_specs(cls, bands: "Iterable[str] | None") -> list[BandSpec]:
        """Like the base class, plus the ``vv``/``vh`` aliases of the single ``sar`` band."""
        if bands is None:
            return list(cls.bands)
        sar = cls.bands[0]
        return [
            replace(sar, name=b, source_name=b)
            if b in cls.band_aliases
            else super(OpenEarthMapSAR, cls).select_band_specs([b])[0]
            for b in bands
        ]

    @classmethod
    def split_filenames(cls, split: str) -> list[str]:
        """Return the official membership in numeric order."""
        cls.check_split(split)
        prefix = cls.split_prefixes[split]
        return [f"{prefix}_{index:03d}.tif" for index in range(1, cls.split_sizes[split] + 1)]

    @classmethod
    def split_paths(cls, root: Path, split: str) -> list[tuple[Path, Path]]:
        """Validate exact image/label membership and return numerically ordered pairs."""
        names = cls.split_filenames(split)
        for kind in ("sar_images", "labels"):
            directory = root / split / kind
            actual = {
                path.relative_to(directory).as_posix()
                for path in directory.rglob("*")
                if path.is_file() and path.suffix.lower() in {".tif", ".tiff"}
            }
            missing, extra = set(names) - actual, actual - set(names)
            if missing:
                raise FileNotFoundError(
                    f"OpenEarthMap-SAR: {directory} missing {len(missing)} TIFFs "
                    f"(e.g. {min(missing)})"
                )
            if extra:
                raise ValueError(f"OpenEarthMap-SAR: unexpected TIFF in {directory}: {min(extra)}")
        return [
            (root / split / "sar_images" / name, root / split / "labels" / name) for name in names
        ]

    @staticmethod
    def decode_mask(mask: np.ndarray, path: Path) -> np.ndarray:
        """Map native labels 1..8 to 0..7 and native zero to the ignore index 255."""
        if np.any(mask > 8):
            raise ValueError(f"OpenEarthMap-SAR: native labels outside 0..8 in {path}")
        return np.where(mask == 0, IGNORE_INDEX, mask - 1)

    @override
    def get_dataset(
        self,
        split: str,
        *,
        partition: str = "default",
        bands: tuple[str, ...] | None = None,
        transform: Callable[[Sample], Sample] | None = None,
    ) -> Dataset[Sample]:
        """Load raw SAR bytes as float32 and remap native labels to eight classes."""
        if partition != "default":
            raise ValueError("OpenEarthMap-SAR supports only the default partition")
        specs = self.select_band_specs(bands)
        if not specs or len({b.name for b in specs}) != len(specs):
            raise ValueError(
                "OpenEarthMap-SAR needs the sar band (or its vv/vh aliases), each at most once"
            )
        transform = select_bands([0] * len(specs), 1, transform)
        paths = self.split_paths(self.data_root(), split)
        return UInt8TilePairs(paths, self.raster_size, self.decode_mask, transform)
