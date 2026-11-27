"""Dataset metadata and split-loading contracts.

Each :class:`BenchDataset` declares metadata and loads a PyTorch dataset for each split.

Each family fixes its data root under ``data/``, relative to the working directory.

Torch is imported only for type checking so metadata stays available without loading it.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal

from geo_eval_harness.bands import BandSpec

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from torch.utils.data import Dataset

__all__ = ["BandSpec", "BenchDataset", "Footprint", "aerial_rgb_bands"]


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


@dataclass(frozen=True)
class Footprint:
    """Where and when a sample was observed: its pixel grid and calendar year.

    Attributes:
        crs: Coordinate reference system, e.g. ``"EPSG:32632"``.
        transform: Affine pixel-to-CRS transform in rasterio order ``(a, b, c, d, e, f)``.
        shape: Raster ``(height, width)`` in pixels.
        year: Calendar year of the observation.
    """

    crs: str
    transform: tuple[float, float, float, float, float, float]
    shape: tuple[int, int]
    year: int


class BenchDataset(ABC):
    """Abstract base class for benchmark datasets.

    Subclasses must define the class-level metadata attributes listed below
    and implement :meth:`get_dataset`.

    Attributes:
        name: Dataset identifier used on the command line (e.g. ``"m-eurosat"``).
        data_dir: Directory under ``data/`` holding the files, for wrappers outside V1/V2.
        task: ``"classification"`` or ``"segmentation"``.
        num_classes: Number of output classes.
        class_names: Class names indexed by label, declared by classification datasets.
        bands: Ordered list of all available spectral bands with statistics.
        rgb_bands: Short names of the bands to use for RGB-only mode.
        split_sizes: Number of samples per split for the *default* partition,
            keyed by ``"train"``, ``"val"``, ``"test"``.
        multilabel: Whether labels are multi-hot (e.g. BigEarthNet).
        supports_partitions: Whether the dataset honors a non-default
            ``partition`` argument (V1 GeoBench datasets do; V2 does not).
    """

    name: str
    data_dir: ClassVar[str]
    task: Literal["classification", "segmentation"]
    num_classes: int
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
        transform: "Callable | None" = None,
    ) -> "Dataset":
        """Return a PyTorch :class:`~torch.utils.data.Dataset` for a split.

        Datasets always emit raw float32 values; normalization is the
        :class:`~geo_eval_harness.models.interface.BenchModel`'s job.

        Args:
            split: ``"train"``, ``"val"``, or ``"test"``.
            partition: Partition name (V1 only, e.g. ``"0.01x_train"``).
                Ignored by datasets where :attr:`supports_partitions` is
                ``False``.
            bands: Tuple of canonical band names to load. ``None`` loads all.
            transform: Optional sample transform callable.
        """

    def footprint(self, dataset: "Dataset", index: int) -> Footprint:
        """Return the footprint of sample *index* of a split from :meth:`get_dataset`.

        Datasets without georeferenced samples do not override this.
        """
        raise NotImplementedError(f"{self.name} samples have no geographic footprint")
