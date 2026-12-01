"""GeoBench V1 loaders for local HDF5 files and WebDataset shards.

HDF5 samples require JSON metadata and partition files, not the upstream ``geobench`` package.

Standard V1 downloads use JSON tar shards instead.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar, Literal, Protocol, cast, override

import h5py
import numpy as np
from torch.utils.data import Dataset

from ._metadata import read_hdf5_metadata
from ._v1_samples import band_key, build_sample, read_split_ids
from .base import BenchDataset

V1_ROOT = Path("data/classification_v1.0")
V1_SHARDED_ROOT = Path("data/classification_v1.0_wds")


class _V1Reader(Protocol):
    """Metadata-only label reader implemented by both V1 split datasets."""

    def labels(self) -> np.ndarray:
        """Return every sample's metadata label in index order without reading its bands."""
        ...


class GeoBenchv1(Dataset[dict[str, Any]]):
    """PyTorch Dataset for GeoBench V1 classification benchmarks.

    Args:
        root: Path to the GeoBench V1 collection (e.g. ``data/classification_v1.0``).
        dataset_name: Dataset name (e.g. ``"m-eurosat"``).
        split: Split name (``"train"``, ``"valid"``, or ``"test"``).
        partition: Partition name (e.g. ``"default"``, ``"0.01x_train"``).
        bands: Tuple of source band names (``"04 - Red"``, etc.) to load. If
            ``None``, loads all bands present in the first sample.
        transform: Optional callable applied to each sample dict.
    """

    def __init__(  # noqa: PLR0913 - public dataset constructor.
        self,
        root: str | Path,
        dataset_name: str,
        split: Literal["train", "valid", "test"],
        partition: str = "default",
        bands: tuple[str, ...] | None = None,
        transform: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        super().__init__()
        self.transform = transform

        self.dataset_dir = Path(root) / dataset_name
        if not self.dataset_dir.exists():
            raise FileNotFoundError(f"Dataset directory not found: {self.dataset_dir}")

        self.sample_ids = read_split_ids(self.dataset_dir, partition, split)

        if bands is None:
            sample_meta = self._load_sample_metadata(self.sample_ids[0])
            self.band_names: list[str] = list(sample_meta["bands_order"])
        else:
            self.band_names = list(bands)

    def _load_sample_metadata(self, sample_id: str) -> dict[str, Any]:
        """Load JSON metadata from HDF5 attributes."""
        sample_path = self.dataset_dir / f"{sample_id}.hdf5"
        with h5py.File(sample_path, "r") as f:
            return read_hdf5_metadata(f.attrs)

    def __len__(self) -> int:
        return len(self.sample_ids)

    def labels(self) -> np.ndarray:
        """Return every sample's metadata label in index order without reading its bands."""
        return np.array(
            [self._load_sample_metadata(sid)["label"] for sid in self.sample_ids],
            dtype=np.int64,
        )

    @override
    def __getitem__(self, index: int) -> dict[str, Any]:
        sample_id = self.sample_ids[index]
        sample_path = self.dataset_dir / f"{sample_id}.hdf5"
        label = self._load_sample_metadata(sample_id)["label"]
        with h5py.File(sample_path, "r") as f:
            available = list(f.keys())
            bands = [f[band_key(name, available, sample_path)][:] for name in self.band_names]
        return build_sample(bands, label, sample_id, self.transform)


class _V1Dataset(BenchDataset):
    """Load GeoBench V1 splits for wrappers that declare dataset metadata.

    ``class_names`` copy each dataset's ``task_specs.pkl`` from the original
    ``recursix/geo-bench-1.0`` release, whose order matches the stored labels.
    """

    task = "classification"
    rgb_bands: ClassVar[list[str]] = ["red", "green", "blue"]
    supports_partitions = True

    @classmethod
    @override
    def data_root(cls) -> Path:
        return V1_ROOT

    @override
    def get_dataset(
        self,
        split: str,
        *,
        partition: str = "default",
        bands: tuple[str, ...] | None = None,
        transform: Callable[..., Any] | None = None,
    ) -> Dataset[Any]:
        """Return a torch :class:`Dataset` for the split (raw values).

        Loaders are tried in this order:

        1. **Sharded WebDataset** at :data:`V1_SHARDED_ROOT` if shards exist locally.
        2. **Custom JSON-metadata HDF5** at :data:`V1_ROOT` if present.

        Missing data must be downloaded with ``geo-eval-harness download`` first.
        """
        v1_split: Literal["train", "valid", "test"]
        if split == "val":
            v1_split = "valid"
        elif split in ("train", "valid", "test"):
            v1_split = split
        else:
            raise ValueError(f"Unknown split {split!r}. Expected train, val, valid, or test.")
        source_bands = tuple(spec.source_name for spec in self.select_band_specs(bands))

        sharded_dir = V1_SHARDED_ROOT / self.name
        if sharded_dir.exists() and any(sharded_dir.glob("shard_*.tar")):
            from ._v1_webdataset import GeoBenchv1Sharded

            reader, root = GeoBenchv1Sharded, V1_SHARDED_ROOT
        elif (self.data_root() / self.name).exists():
            reader, root = GeoBenchv1, self.data_root()
        else:
            raise FileNotFoundError(f"GeoBench V1 dataset '{self.name}' is not downloaded")
        return reader(
            root=root,
            dataset_name=self.name,
            split=v1_split,
            partition=partition,
            bands=source_bands,
            transform=transform,
        )

    @override
    def split_labels(self, dataset: Dataset[Any]) -> np.ndarray | None:
        """Return each sample's class index from its metadata, or ``None`` for multi-label sets."""
        if self.multilabel:
            return None
        return cast(_V1Reader, dataset).labels()
