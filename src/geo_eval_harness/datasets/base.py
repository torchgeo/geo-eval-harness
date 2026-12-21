"""Dataset metadata and split-loading contracts.

Each :class:`BenchDataset` declares metadata and loads a PyTorch dataset for each split.

Each family fixes its data root under ``data/``, relative to the working directory.

Torch is imported only for type checking so metadata stays available without loading it.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from geo_eval_harness.bands import BandSpec

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    import numpy
    import torch.utils.data
    from torch.utils.data import Dataset

type DatasetTask = Literal["classification", "segmentation", "pixelwise_regression"]

__all__ = ["BandSpec", "BenchDataset", "DatasetTask", "TargetNormalization", "aerial_rgb_bands"]


@dataclass(frozen=True)
class TargetNormalization:
    """Affine map between pixelwise regression targets and the values a probe trains on.

    Targets are min-max scaled with ``minimum`` and ``maximum``, then z-scored with ``mean`` and
    ``std``, the statistics of the scaled targets (as ImageNet statistics follow dividing pixels
    by 255). The defaults leave targets unchanged.
    """

    minimum: float = 0.0
    maximum: float = 1.0
    mean: float = 0.0
    std: float = 1.0

    def __post_init__(self) -> None:
        if self.maximum <= self.minimum:
            raise ValueError("Target maximum must exceed the minimum.")
        if self.std <= 0:
            raise ValueError("Target standard deviation must be positive.")

    @property
    def scale(self) -> float:
        """Factor that converts errors on normalized targets back to the target's units."""
        return (self.maximum - self.minimum) * self.std

    def normalize(self, target: "torch.Tensor", *, clip: bool = False) -> "torch.Tensor":
        """Map targets in their units to the values the probe trains on.

        With ``clip``, targets outside ``[minimum, maximum]`` are clamped to that range first.
        """
        scaled = (target - self.minimum) / (self.maximum - self.minimum)
        if clip:
            scaled = scaled.clamp(0.0, 1.0)
        return (scaled - self.mean) / self.std

    def denormalize(self, target: "torch.Tensor") -> "torch.Tensor":
        """Invert :meth:`normalize`, returning values in the target's units."""
        return (target * self.std + self.mean) * (self.maximum - self.minimum) + self.minimum


def aerial_rgb_bands(
    mean: tuple[float, float, float], std: tuple[float, float, float]
) -> list[BandSpec]:
    """Return red, green, and blue specs for 8-bit aerial imagery, given train-split statistics.

    The wavelengths are nominal visible-light centers, not measured sensor responses.
    """
    channels = (("red", "R", 0.65), ("green", "G", 0.55), ("blue", "B", 0.45))
    return [
        BandSpec("aerial", name, source, mean=m, std=s, min=0, max=255, wavelength_um=wavelength)
        for (name, source, wavelength), m, s in zip(channels, mean, std, strict=True)
    ]


class BenchDataset(ABC):
    """Abstract base class for benchmark datasets.

    Subclasses must define the class-level metadata attributes listed below
    and implement :meth:`get_dataset`.

    Attributes:
        name: Dataset identifier used on the command line (e.g. ``"eurosat-spatial"``).
        data_dir: Directory under ``data/`` holding the files, for wrappers outside V1/V2.
        task: ``"classification"``, ``"segmentation"``, or ``"pixelwise_regression"``.
        num_classes: Number of output classes (1 for pixelwise regression).
        target_normalization: How the loader normalizes pixelwise regression targets for
            training; metrics invert it to report errors in the target's units.
        class_names: Class names indexed by label, declared by classification datasets.
        bands: Ordered list of all available spectral bands with statistics.
        rgb_bands: Short names of the bands to use for RGB-only mode.
        split_sizes: Number of samples per split for the *default* partition,
            keyed by ``"train"``, ``"val"``, ``"test"``.
        multilabel: Whether labels are multi-hot (e.g. BigEarthNet).
        supports_partitions: Whether the dataset supports non-default training partitions.
    """

    name: str
    data_dir: ClassVar[str]
    task: DatasetTask
    num_classes: int
    target_normalization: ClassVar[TargetNormalization] = TargetNormalization()
    class_names: ClassVar[tuple[str, ...]]
    bands: ClassVar[list[BandSpec]]
    rgb_bands: ClassVar[list[str]]
    split_sizes: ClassVar[dict[str, int]]
    multilabel: bool = False
    supports_partitions: bool = False

    @property
    def rgb_indices(self) -> list[int]:
        """Indices into :attr:`bands` for the RGB subset."""
        names = [b.name for b in self.bands]
        return [names.index(s) for s in self.rgb_bands if s in names]

    @classmethod
    def data_root(cls) -> Path:
        """Return the directory the loader reads: ``data/<data_dir>``.

        V1/V2 wrappers override this with the *parent* directory containing per-dataset
        subdirectories (e.g. ``data/classification_v1.0``).
        """
        return Path("data") / cls.data_dir

    @classmethod
    def select_band_specs(cls, bands: "Iterable[str] | None") -> list[BandSpec]:
        """Return the :class:`BandSpec` entries matching *bands*.

        Preserves the order given by *bands*. Raises ``ValueError`` if any
        requested band is not declared on the dataset.
        """
        if bands is None:
            return list(cls.bands)
        by_name = {b.name: b for b in cls.bands}
        result: list[BandSpec] = []
        for name in bands:
            if name not in by_name:
                raise ValueError(
                    f"{cls.__name__}: unknown band {name!r}; available: {sorted(by_name)}"
                )
            result.append(by_name[name])
        return result

    @classmethod
    def resolve_band_specs(cls, selection: "str | Iterable[str]") -> list[BandSpec]:
        """Resolve ``rgb``, ``all``, or explicit names using this dataset's metadata.

        Band order and objects are preserved without loading dataset samples.
        """
        if not isinstance(selection, str):
            return cls.select_band_specs(selection)
        if selection == "rgb":
            return cls.select_band_specs(cls.rgb_bands)
        if selection == "all":
            return cls.select_band_specs(None)
        raise ValueError(
            f"Unknown band selection {selection!r}; use rgb, all, or explicit band names"
        )

    @classmethod
    def band_indices(cls, bands: "Iterable[str] | None") -> list[int]:
        """Return each selected band's position in :attr:`bands`, in the order requested.

        ``None`` selects every band. Raises ``ValueError`` if a band is not declared.
        """
        return [cls.bands.index(spec) for spec in cls.select_band_specs(bands)]

    @staticmethod
    def check_split(split: str) -> Literal["train", "val", "test"]:
        """Return *split* after checking it is ``train``, ``val``, or ``test``.

        Raises:
            ValueError: If *split* is not ``train``, ``val``, or ``test``.
        """
        if split not in ("train", "val", "test"):
            raise ValueError(f"Unknown split {split!r}. Expected train, val, or test.")
        return split

    @abstractmethod
    def get_dataset(
        self,
        split: str,
        *,
        partition: str = "default",
        bands: tuple[str, ...] | None = None,
        transform: "Callable[..., Any] | None" = None,
    ) -> "Dataset[Any]":
        """Return a PyTorch :class:`~torch.utils.data.Dataset` for a split.

        Datasets always emit raw float32 values; normalization is the
        :class:`~geo_eval_harness.models.interface.BenchModel`'s job.

        Args:
            split: ``"train"``, ``"val"``, or ``"test"``.
            partition: Training partition name. Non-default names depend on the dataset
                and require :attr:`supports_partitions` to be ``True``. The runner uses
                ``"default"`` for validation and test splits.
            bands: Tuple of canonical band names to load. ``None`` loads all.
            transform: Optional sample transform callable.
        """

    def split_labels(self, dataset: "torch.utils.data.Dataset[Any]") -> "numpy.ndarray | None":
        """Return the label of every sample of a :meth:`get_dataset` split without reading images.

        Few-shot runs use these labels to embed only the training samples their episodes draw.
        Single-label :class:`torchvision.datasets.ImageFolder` splits are read from
        ``dataset.targets``; subclasses with other split types override this method or keep the
        ``None`` fallback.

        Args:
            dataset: A split returned by this object's :meth:`get_dataset`.

        Returns:
            Integer class indices in dataset order, shape ``(len(dataset),)``, or ``None``.
        """
        if self.task != "classification" or self.multilabel:
            return None
        import numpy as np
        from torchvision.datasets import ImageFolder

        if isinstance(dataset, ImageFolder):
            return np.asarray(dataset.targets, dtype=np.int64)
        return None
