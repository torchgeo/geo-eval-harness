# Copyright (c) TorchGeo Contributors. All rights reserved.
# Licensed under the MIT License.

"""BRIGHT post-event SAR building damage segmentation."""

from collections.abc import Callable, Iterable
from dataclasses import replace
from importlib.resources import files
from pathlib import Path
from typing import ClassVar, override

import numpy as np
from torch.utils.data import Dataset
from torchgeo.datasets.utils import Sample

from ._tile_pairs import UInt8TilePairs
from ._transforms import select_bands
from .base import BandSpec, BenchDataset


class BRIGHTPostSAR(BenchDataset):
    """Building damage segmentation from very-high-resolution post-event SAR (BRIGHT).

    BRIGHT pairs pre-event optical and post-event SAR tiles over 14 disasters. This benchmark
    uses only the post-event SAR (Capella and Umbra X-band, single-polarization, 0.3-0.6 m GSD,
    1024 x 1024 px) and the authors' ``standard_ML`` split (2,918 / 450 / 878 tiles; every event
    appears in every split). Images are 8-bit display-scaled amplitude, read as raw float32 in
    0..255; zero is the swath fill value but is kept, because labeled buildings overlap it.
    Masks keep the native classes: 0 background, 1 intact, 2 damaged, 3 destroyed. No pixel is
    ignored.

    Source: Chen et al., "BRIGHT", ESSD 17, 2025 (https://github.com/ChenHongruixuan/BRIGHT),
    files ``post-event.zip`` and ``target.zip`` from the ``Kullervo/BRIGHT`` Hugging Face
    dataset. SAR is CC-BY-4.0; labels follow the per-event optical license (mostly CC-BY-NC-4.0).
    """

    name = "bright-post-sar"
    data_dir = "bright-post-sar"
    task = "segmentation"
    num_classes = 4
    rgb_bands: ClassVar[list[str]] = ["sar"]
    split_sizes: ClassVar[dict[str, int]] = {"train": 2918, "val": 450, "test": 878}
    raster_size: ClassVar[int] = 1024
    # Train split, zeros included:
    # python scripts/compute_band_statistics.py --dataset bright-post-sar
    bands: ClassVar[list[BandSpec]] = [
        BandSpec(
            "sar", "sar", "sar", mean=56.8231, std=45.8553, min=0, max=255, wavelength_um=None
        ),
    ]

    #: Opt-in aliases for models that only accept Sentinel-1 polarizations, as in
    #: ``openearthmap-sar``: ``--bands vv`` (or ``vv,vh``) feeds the single X-band SAR channel under
    #: that name with the same statistics. An adapter for comparison, not a physical match.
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
            else super(BRIGHTPostSAR, cls).select_band_specs([b])[0]
            for b in bands
        ]

    @classmethod
    def split_ids(cls, split: str) -> list[str]:
        """Return the packaged, sorted tile ids (``<event>_<8 digits>``) of one split."""
        cls.check_split(split)
        splits = files("geo_eval_harness").joinpath("datasets", "splits", "bright-post-sar")
        return splits.joinpath(f"{split}.txt").read_text().split()

    @classmethod
    def split_paths(cls, root: Path, split: str) -> list[tuple[Path, Path]]:
        """Return the split's (SAR, mask) pairs, failing if any file is missing."""
        pairs = [
            (
                root / "post-event" / f"{tile}_post_disaster.tif",
                root / "target" / f"{tile}_building_damage.tif",
            )
            for tile in cls.split_ids(split)
        ]
        missing = [path for pair in pairs for path in pair if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                f"BRIGHT: {len(missing)} {split} files missing (e.g. {missing[0]})"
            )
        return pairs

    @classmethod
    def decode_mask(cls, mask: np.ndarray, path: Path) -> np.ndarray:
        """Return the native damage labels after checking their range."""
        if np.any(mask >= cls.num_classes):
            raise ValueError(f"BRIGHT: damage labels outside 0..3 in {path}")
        return mask

    def channel_copies(self, bands: tuple[str, ...] | None) -> int:
        """Return one copy of the SAR channel per selected ``sar``/``vv``/``vh`` band."""
        specs = self.select_band_specs(bands)
        if not specs or len({b.name for b in specs}) != len(specs):
            raise ValueError("BRIGHT needs the sar band (or its vv/vh aliases), each at most once")
        return len(specs)

    @override
    def get_dataset(
        self,
        split: str,
        *,
        partition: str = "default",
        bands: tuple[str, ...] | None = None,
        transform: Callable[[Sample], Sample] | None = None,
    ) -> Dataset[Sample]:
        """Load raw post-event SAR bytes as float32 with native damage labels."""
        if partition != "default":
            raise ValueError("BRIGHT supports only the default partition")
        transform = select_bands([0] * self.channel_copies(bands), 1, transform)
        paths = self.split_paths(self.data_root(), split)
        return UInt8TilePairs(paths, self.raster_size, self.decode_mask, transform)


class BRIGHTPostSARRGB(BRIGHTPostSAR):
    """BRIGHT post-event SAR served as a 3-channel RGB-like image (same tiles, labels and splits).

    The single SAR amplitude channel is repeated into ``red``/``green``/``blue`` band specs on
    sensor ``aerial`` without wavelengths, with the SAR statistics on each, as CaFFe-as-RGB does.
    Every model then uses its standard RGB setup (timm stems, DOFA/Panopticon default RGB
    wavelengths, TerraMind's RGB modality, OlmoEarth's aerial RGB path), so models without a
    single-band SAR input can run BRIGHT. Pseudo-RGB from SAR is a modeling choice; selecting
    fewer bands gives fewer copies of the same channel.
    """

    name = "bright-post-sar-rgb"
    rgb_bands: ClassVar[list[str]] = ["red", "green", "blue"]
    band_aliases: ClassVar[tuple[str, ...]] = ()
    bands: ClassVar[list[BandSpec]] = [
        BandSpec("aerial", name, "sar", mean=56.8231, std=45.8553, min=0, max=255)
        for name in ("red", "green", "blue")
    ]

    @override
    def channel_copies(self, bands: tuple[str, ...] | None) -> int:
        """Return one copy of the SAR channel per selected band."""
        return len(self.select_band_specs(bands))
