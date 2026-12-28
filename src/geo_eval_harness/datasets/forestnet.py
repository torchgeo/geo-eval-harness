"""Forestnet (GeoBench V2) benchmark dataset."""

from collections.abc import Callable, Sized
from typing import Any, ClassVar, cast, override

from torch.utils.data import Dataset

from .base import BandSpec
from .geobench_v2 import V2_REVISIONS, _V2Dataset


class Forestnet(_V2Dataset):
    """Landsat-8 forest-change classification (12 classes).

    The cleaned GeoBench V2 release uses Sentinel-2 band codes for the Landsat chips.
    """

    name = "forestnet"
    data_revision = V2_REVISIONS[name]
    task = "classification"
    num_classes = 12
    class_names: ClassVar[tuple[str, ...]] = (
        "Oil palm plantation",
        "Timber plantation",
        "Other large-scale plantations",
        "Grassland/shrubland",
        "Small-scale agriculture",
        "Small-scale mixed plantation",
        "Small-scale oil palm plantation",
        "Mining",
        "Fish pond",
        "Logging road",
        "Secondary forest",
        "Other",
    )
    rgb_bands: ClassVar[list[str]] = ["red", "green", "blue"]
    split_sizes: ClassVar[dict[str, int]] = {"train": 4201, "val": 746, "test": 807}

    # fmt: off
    bands: ClassVar[list[BandSpec]] = [
        # Landsat 8 OLI band centers, as in landsatbench. The chips are pan-sharpened to 15 m.
        BandSpec("landsat", "blue", "B02", mean=15.39, std=16.34, min=0, max=255, wavelength_um=0.482, gsd=15.0),
        BandSpec("landsat", "green", "B03", mean=29.28, std=15.29, min=0, max=255, wavelength_um=0.562, gsd=15.0),
        BandSpec("landsat", "red", "B04", mean=21.16, std=17.14, min=0, max=255, wavelength_um=0.655, gsd=15.0),
        BandSpec("landsat", "nir", "B8A", mean=82.50, std=20.47, min=0, max=250, wavelength_um=0.865, gsd=15.0),
        BandSpec("landsat", "swir_1", "B11", mean=40.01, std=14.17, min=0, max=255, wavelength_um=1.609, gsd=15.0),
        BandSpec("landsat", "swir_2", "B12", mean=18.08, std=9.67, min=0, max=255, wavelength_um=2.201, gsd=15.0),
    ]
    # fmt: on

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
        """Load a Forestnet split and check its size using archive metadata."""
        dataset = super().get_dataset(
            split, partition=partition, bands=bands, transform=transform, time_steps=time_steps
        )
        actual = len(cast(Sized, dataset))
        expected = self.split_sizes["val" if split == "validation" else split]
        if actual != expected:
            path = self.data_root() / self.name
            raise ValueError(
                f"Forestnet {split} split at {path} has {actual} samples, expected {expected} "
                "for the clean release. Remove the local tortilla and redownload with "
                "`geo-eval-harness download geobench_v2 --datasets forestnet`."
            )
        return dataset
