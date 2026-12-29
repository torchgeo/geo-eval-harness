"""Image and mask pairs stored as single-band uint8 GeoTIFF tiles of one fixed size."""

from collections.abc import Callable
from pathlib import Path
from typing import override

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset
from torchgeo.datasets.utils import Sample


class UInt8TilePairs(Dataset[Sample]):
    """Serve ``(1, H, W)`` float32 images with the int64 masks a wrapper decodes.

    Args:
        paths: ``(image_path, mask_path)`` pairs of one split.
        size: Height and width every tile must have.
        decode_mask: Maps a native int64 mask and its path to benchmark labels.
        transform: Optional callable applied to each sample dict.
    """

    def __init__(
        self,
        paths: list[tuple[Path, Path]],
        size: int,
        decode_mask: Callable[[np.ndarray, Path], np.ndarray],
        transform: Callable[[Sample], Sample] | None,
    ) -> None:
        self.paths = paths
        self.size = size
        self.decode_mask = decode_mask
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def _read(self, path: Path) -> np.ndarray:
        size = self.size
        with rasterio.open(path) as raster:
            if raster.count != 1 or raster.dtypes != ("uint8",) or raster.shape != (size, size):
                raise ValueError(
                    f"{path} must be single-band uint8 {size} x {size}; "
                    f"got {raster.count} bands, {raster.dtypes}, {raster.shape}"
                )
            return raster.read(1)

    @override
    def __getitem__(self, index: int) -> Sample:
        image_path, mask_path = self.paths[index]
        image = self._read(image_path).astype(np.float32)
        mask = self.decode_mask(self._read(mask_path).astype(np.int64), mask_path)
        sample = {"image": torch.from_numpy(image[None]), "mask": torch.from_numpy(mask)}
        return self.transform(sample) if self.transform is not None else sample
