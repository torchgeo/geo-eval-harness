"""GeoBench V2 adapters with raw sensor values and shared wrapper defaults."""

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, NamedTuple, Protocol, cast

import torch
import torch.nn as nn
from torch.utils.data import Dataset

from ..hub import load_checksums
from .base import BenchDataset, Footprint

if TYPE_CHECKING:
    import pandas as pd

V2_ROOT = Path("data/geobenchv2")


class _V2Source(NamedTuple):
    """Upstream origin of one GeoBench V2 dataset.

    Attributes:
        upstream_class: Loader class in ``geobench_v2.datasets``.
        revision: Pinned ``aialliance/<name>`` commit; archive digests are in
            checksums/geobench_v2.sha256.
        val_split: Name the loader gives the validation split.
    """

    upstream_class: str
    revision: str
    val_split: str = "validation"


# fmt: off
_V2_SOURCES: dict[str, _V2Source] = {
    "benv2": _V2Source("GeoBenchBENV2", "20ac91314d2959d585faef744e07a2beb219759d"),
    "burn_scars": _V2Source("GeoBenchBurnScars", "a31f44bd17e4889c33777576068a14461c9e436a"),
    "caffe": _V2Source("GeoBenchCaFFe", "9c8b0e8886cbb9a91c4ef90d8676df9462d9afbd"),
    "cloudsen12": _V2Source("GeoBenchCloudSen12", "7b72e755b787231c2263ad70c9d04eba38bdbb93"),
    "dynamic_earthnet": _V2Source("GeoBenchDynamicEarthNet", "b5374f7ad00aeedf8436029aab09d23362e319cd"),
    "flair2": _V2Source("GeoBenchFLAIR2", "e81a78d922f6e60953e5bab6404b1fc21896fdd1"),
    "forestnet": _V2Source("GeoBenchForestnet", "06c344cebeba8cc176688dceb48ff1a0b98327d4"),
    "fotw": _V2Source("GeoBenchFieldsOfTheWorld", "53840eaa234c6e9dee8a21776b872b208998a946"),
    "kuro_siwo": _V2Source("GeoBenchKuroSiwo", "25997dc683df721de44fe6f68a4ce1b36f4562eb", val_split="val"),
    "pastis": _V2Source("GeoBenchPASTIS", "b4918975bf6650250715a0f922fd496266737a96"),
    "so2sat": _V2Source("GeoBenchSo2Sat", "dcaca83bf7acb78d92e5161499a1bb5d09716536"),
    "spacenet2": _V2Source("GeoBenchSpaceNet2", "6e31423205fe0f4d11f7c3f29b2ab9590d0f97c1"),
    "spacenet7": _V2Source("GeoBenchSpaceNet7", "fd2305b12db018e365c0d9831041e4a9e395d4bf"),
    "treesatai": _V2Source("GeoBenchTreeSatAI", "f3305edc75e6bb4679129f068f877dbff04e6e43"),
}
# fmt: on

V2_REVISIONS: dict[str, str] = {name: source.revision for name, source in _V2_SOURCES.items()}


def list_v2_datasets() -> list[str]:
    """Return the sorted set of dataset names handled by the V2 adapter."""
    return sorted(_V2_SOURCES)


def v2_checksums(dataset: str) -> dict[str, str]:
    """Return one dataset's archive digests, keyed by file name within its directory."""
    prefix = f"{dataset}/"
    return {
        name.removeprefix(prefix): digest
        for name, digest in load_checksums("geobench_v2.sha256").items()
        if name.startswith(prefix)
    }


class _ChainedTransform:
    """Canonicalize an upstream V2 sample, then apply the framework transform."""

    def __init__(self, canonicalize: Callable[[dict], dict], transform: Callable | None) -> None:
        self.canonicalize = canonicalize
        self.transform = transform
        #: ``resized_from`` of the latest sample. Upstream loaders that stack sensors rebuild
        #: the sample after the transform and drop extra keys, so the dataset re-attaches it.
        self.last_resized_from: tuple[int, int] | None = None

    def __call__(self, sample: dict) -> dict:
        sample = self.canonicalize(sample)
        if self.transform is None:
            return sample
        if "image" in sample:
            sample = self.transform(sample)
            self.last_resized_from = sample.get("resized_from")
            return sample
        image_keys = [k for k in sample if k.startswith("image_")]
        for index, key in enumerate(image_keys):
            wrapped = {"image": sample[key]}
            if index == 0 and "mask" in sample:
                wrapped["mask"] = sample["mask"]
            wrapped = self.transform(wrapped)
            sample[key] = wrapped["image"]
            if index == 0:
                self.last_resized_from = wrapped.get("resized_from")
            if "mask" in wrapped:
                sample["mask"] = wrapped["mask"]
        return sample


class GeoBenchv2(Dataset):
    """Load a GeoBench V2 dataset through its upstream class.

    Args:
        root: Path to the GeoBench V2 collection root (the directory
            containing per-dataset subdirectories, e.g. ``data/geobenchv2``).
        dataset_name: One of :func:`list_v2_datasets`.
        split: ``"train"``, ``"val"``, or ``"test"``.
        band_order: Bands to load in upstream-expected shape (a flat ``list``
            for single-modality datasets, or ``dict[modality, list[str]]`` for
            multi-modality ones).
        transforms: Optional sample transform forwarded to the upstream class.
        **kwargs: Additional keyword arguments forwarded to the upstream class.
    """

    def __init__(
        self,
        root: str | Path,
        dataset_name: str,
        split: str,
        *,
        band_order: object,
        transforms: Callable | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        # Import GeoBench V2 only when needed to keep CLI startup fast.
        import geobench_v2.datasets as _gb_v2

        source = _V2_SOURCES[dataset_name]
        cls: type[Dataset] = getattr(_gb_v2, source.upstream_class)
        upstream_split = source.val_split if split == "val" else split

        forward: dict[str, object] = {
            "root": Path(root) / dataset_name,
            "split": upstream_split,
            "transforms": transforms,
            "band_order": band_order,
        }
        forward.update(kwargs)

        self._inner: Dataset = cls(**forward)
        self._chained = transforms if isinstance(transforms, _ChainedTransform) else None

    def __len__(self) -> int:
        return len(self._inner)  # type: ignore[arg-type]

    def __getitem__(self, index: int) -> dict:
        sample = self._inner[index]
        if (
            self._chained is not None
            and self._chained.last_resized_from is not None
            and "resized_from" not in sample
        ):
            # Models that scale their GSD by the resize read this from the sample.
            sample["resized_from"] = self._chained.last_resized_from
        return sample

    def assets(self, index: int) -> "pd.DataFrame":
        """Return the upstream asset table (one row per file, with STAC fields) of a sample."""
        return self._inner.data_df.read(index)  # type: ignore[attr-defined]


def stac_footprint(row: "pd.Series") -> Footprint:
    """Build a footprint from one asset row's ``stac:*`` fields.

    ``stac:geotransform`` is in GDAL order; ``stac:time_start`` is either an
    integer year or POSIX seconds.
    """
    x0, a, b, y0, d, e = (float(value) for value in row["stac:geotransform"])
    height, width = (int(value) for value in row["stac:raster_shape"])
    time = float(row["stac:time_start"])
    year = int(time) if time < 10_000 else datetime.fromtimestamp(time, UTC).year
    return Footprint(str(row["stac:crs"]), (a, b, x0, d, e, y0), (height, width), year)


class _AssetSource(Protocol):
    def assets(self, index: int) -> "pd.DataFrame": ...


class _TimeFirstDataset(Dataset):
    """Return upstream ``(C, T, H, W)`` time series as ``(T, C, H, W)``."""

    def __init__(self, dataset: GeoBenchv2) -> None:
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict:
        sample = self.dataset[index]
        sample["image"] = sample["image"].movedim(0, 1)
        return sample


class _V2Dataset(BenchDataset):
    """Base class for every GeoBench V2 wrapper.

    Use ``band_order_strategy = "by_sensor"`` when the upstream loader groups bands by sensor.

    Override :meth:`canonicalize_sample` for different sample keys or temporal shapes.

    :attr:`upstream_kwargs` overrides loader arguments.
    """

    band_order_strategy: Literal["flat", "by_sensor"] = "flat"

    #: Override upstream loader defaults here, including ``return_stacked_image``.
    upstream_kwargs: ClassVar[dict[str, object]] = {}

    #: Whether the upstream loader accepts a time axis (``num_time_steps``).
    multi_temporal: ClassVar[bool] = False

    #: Upstream asset (``tortilla:id``) whose grid and time define ``footprint()``.
    footprint_asset: ClassVar[str | None] = None

    @classmethod
    def data_root(cls) -> Path:
        return V2_ROOT

    def build_band_order(self, bands: tuple[str, ...] | None) -> object:
        """Translate canonical band names into the upstream loader's shape."""
        specs = self.select_band_specs(bands)
        if self.band_order_strategy == "by_sensor":
            grouped: dict[str, list[str]] = {}
            for spec in specs:
                if spec.sensor in grouped and next(reversed(grouped)) != spec.sensor:
                    raise ValueError(
                        f"{self.name} returns each sensor's bands together; list them next to "
                        f"each other (got {', '.join(s.name for s in specs)})."
                    )
                grouped.setdefault(spec.sensor, []).append(spec.source_name)
            return grouped
        return [spec.source_name for spec in specs]

    def canonicalize_sample(self, sample: dict) -> dict:
        """Adapt an upstream sample to ``image`` and ``label``/``mask`` keys.

        The default is a no-op; override for image pairs or temporal stacks.
        """
        return sample

    def footprint(self, dataset: Dataset, index: int) -> Footprint:
        """Read the footprint of :attr:`footprint_asset` from the upstream STAC metadata.

        *dataset* is a split from :meth:`get_dataset`, or any object with an ``assets(index)``
        method returning the upstream asset table.
        """
        if self.footprint_asset is None:
            return super().footprint(dataset, index)
        if isinstance(dataset, _TimeFirstDataset):
            dataset = dataset.dataset
        assets = cast("_AssetSource", dataset).assets(index)
        rows = assets[assets["tortilla:id"] == self.footprint_asset]
        if len(rows) != 1:
            raise ValueError(f"{self.name}[{index}] has no unique {self.footprint_asset!r} asset")
        return stac_footprint(rows.iloc[0])

    def get_dataset(
        self,
        split: str,
        *,
        partition: str = "default",
        bands: tuple[str, ...] | None = None,
        transform: Callable | None = None,
        time_steps: int | None = None,
    ) -> Dataset:
        """Return raw sensor values for a split.

        Use ``nn.Identity`` upstream; ``BenchModel`` owns per-channel normalization.
        ``time_steps`` requests a ``(T, C, H, W)`` time series and needs :attr:`multi_temporal`.
        """
        del partition
        band_order = self.build_band_order(bands)

        kwargs: dict[str, object] = {
            "data_normalizer": nn.Identity,
            "download": False,
        }
        if self.band_order_strategy == "by_sensor":
            kwargs["return_stacked_image"] = True
        kwargs.update(self.upstream_kwargs)
        if time_steps is not None:
            if not self.multi_temporal:
                raise ValueError(f"{self.name} is not multi-temporal; drop time_steps.")
            kwargs["num_time_steps"] = int(time_steps)
            # Upstream joins sensors on the first axis, which must therefore be channels.
            kwargs["temporal_output_format"] = "CTHW"

        dataset = GeoBenchv2(
            root=self.data_root(),
            dataset_name=self.name,
            split=split,
            band_order=band_order,
            transforms=_ChainedTransform(self.canonicalize_sample, transform),
            **kwargs,
        )
        return dataset if time_steps in (None, 1) else _TimeFirstDataset(dataset)


class _OffsetMaskV2Dataset(_V2Dataset):
    """Restore SpaceNet's native two-class building masks.

    Upstream shifts native ``{0, 1}`` masks to ``{1, 2}``, reserving unused class 0.

    Remove that offset so the probe learns only the two real classes.

    See the SpaceNet2/7 loaders in https://github.com/The-AI-Alliance/GEO-Bench-2.
    """

    def canonicalize_sample(self, sample: dict) -> dict:
        """Reverse GeoBench's ``+1`` offset: mask ``1 -> 0``, ``2 -> 1``.

        Clamp reserved class 0 to no-building, avoiding negative labels before resizing.
        """
        mask = sample.get("mask")
        if mask is not None:
            mask = torch.as_tensor(mask)
            sample["mask"] = (mask - 1).clamp_(min=0)
        return sample
