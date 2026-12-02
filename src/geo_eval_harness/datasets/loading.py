"""Dataset registry, band selection, resizing, and split dataloaders.

Wrapper modules and torch load only when needed; listing datasets does not import them.
"""

import logging
from importlib import import_module
from typing import TYPE_CHECKING, Any, NamedTuple

from ..errors import MissingDatasetError
from .base import BenchDataset, DatasetTask, TargetNormalization

if TYPE_CHECKING:
    from collections.abc import Iterable

    import torch
    from torch.utils.data import DataLoader, Dataset

logger = logging.getLogger(__name__)


#: ``geo-eval-harness download`` targets whose members are selected with ``--datasets``.
COLLECTIONS: tuple[str, ...] = ("geobench_v1", "geobench_v2")


class DatasetEntry(NamedTuple):
    """One registered dataset, described by strings so catalogs need no wrapper imports.

    Attributes:
        module: Submodule of this package that defines the wrapper.
        class_name: Name of the :class:`BenchDataset` subclass in that module.
        task: Task the wrapper declares.
        download: ``geo-eval-harness download`` target that provides the files: a name in
            :data:`COLLECTIONS`, or a standalone dataset name, which can be another dataset
            whose download provides the files.
    """

    module: str
    class_name: str
    task: DatasetTask
    download: str


# Standalone downloads requested together run in row order.
# fmt: off
_REGISTRY_SPEC: dict[str, DatasetEntry] = {
    # GeoBench V1
    "m-eurosat": DatasetEntry("m_eurosat", "MEurosat", "classification", "geobench_v1"),
    "m-forestnet": DatasetEntry("m_forestnet", "MForestnet", "classification", "geobench_v1"),
    "m-so2sat": DatasetEntry("m_so2sat", "MSo2Sat", "classification", "geobench_v1"),
    "m-pv4ger": DatasetEntry("m_pv4ger", "MPv4ger", "classification", "geobench_v1"),
    "m-brick-kiln": DatasetEntry("m_brick_kiln", "MBrickKiln", "classification", "geobench_v1"),
    "m-bigearthnet": DatasetEntry("m_bigearthnet", "MBigEarthNet", "classification", "geobench_v1"),
    # GeoBench V2
    "benv2": DatasetEntry("benv2", "BENV2", "classification", "geobench_v2"),
    "treesatai": DatasetEntry("treesatai", "TreeSatAI", "classification", "geobench_v2"),
    "so2sat": DatasetEntry("so2sat", "So2Sat", "classification", "geobench_v2"),
    "forestnet": DatasetEntry("forestnet", "Forestnet", "classification", "geobench_v2"),
    "biomassters": DatasetEntry("biomassters", "BioMassters", "pixelwise_regression", "geobench_v2"),
    "caffe": DatasetEntry("caffe", "CaFFe", "segmentation", "geobench_v2"),
    "burn_scars": DatasetEntry("burn_scars", "BurnScars", "segmentation", "geobench_v2"),
    "cloudsen12": DatasetEntry("cloudsen12", "CloudSEN12", "segmentation", "geobench_v2"),
    "dynamic_earthnet": DatasetEntry("dynamic_earthnet", "DynamicEarthNet", "segmentation", "geobench_v2"),
    "flair2": DatasetEntry("flair2", "FLAIR2", "segmentation", "geobench_v2"),
    "fotw": DatasetEntry("fotw", "FieldsOfTheWorld", "segmentation", "geobench_v2"),
    "kuro_siwo": DatasetEntry("kuro_siwo", "KuroSiwo", "segmentation", "geobench_v2"),
    "pastis": DatasetEntry("pastis", "PASTIS", "segmentation", "geobench_v2"),
    "spacenet2": DatasetEntry("spacenet2", "SpaceNet2", "segmentation", "geobench_v2"),
    "spacenet7": DatasetEntry("spacenet7", "SpaceNet7", "segmentation", "geobench_v2"),
    # torchgeo downloaders
    "eurosat": DatasetEntry("eurosat", "EuroSAT", "classification", "eurosat"),
    "eurosat-spatial": DatasetEntry("eurosat", "EuroSATSpatial", "classification", "eurosat"),
    "resisc45": DatasetEntry("resisc45", "RESISC45", "classification", "resisc45"),
    "ucmerced": DatasetEntry("ucmerced", "UCMerced", "classification", "ucmerced"),
    "loveda": DatasetEntry("loveda", "LoveDA", "segmentation", "loveda"),
    "levir-cd-post": DatasetEntry("levir_cd_post", "LEVIRCDPost", "segmentation", "levir-cd-post"),
    "oscd-post": DatasetEntry("oscd_post", "OSCDPost", "segmentation", "oscd-post"),
    # other sources
    "aid": DatasetEntry("aid", "AID", "classification", "aid"),
    "eurosat-sar": DatasetEntry("eurosat_sar", "EuroSATSAR", "classification", "eurosat-sar"),
    "eurosat-sar-spatial": DatasetEntry("eurosat_sar", "EuroSATSARSpatial", "classification", "eurosat-sar"),
    "infrabench-cls": DatasetEntry("infrabench_cls", "InfraBenchCLS", "classification", "infrabench-cls"),
    "eurosat-l": DatasetEntry("landsatbench", "EuroSATL", "classification", "eurosat-l"),
    "eurosat-l-spatial": DatasetEntry("landsatbench", "EuroSATLSpatial", "classification", "eurosat-l"),
    "bigearthnet-l": DatasetEntry("landsatbench", "BigEarthNetL", "classification", "bigearthnet-l"),
    "lc100-l": DatasetEntry("landsatbench", "LC100L", "classification", "lc100-l"),
    "hotosm_buildings": DatasetEntry("hotosm_buildings", "HOTOSMBuildings", "segmentation", "hotosm_buildings"),
    "openearthmap-sar": DatasetEntry("openearthmap_sar", "OpenEarthMapSAR", "segmentation", "openearthmap-sar"),
    "open_cities": DatasetEntry("open_cities", "OpenCities", "segmentation", "open_cities"),
    "bright-post-sar": DatasetEntry("bright_post_sar", "BRIGHTPostSAR", "segmentation", "bright-post-sar"),
    "bright-post-sar-rgb": DatasetEntry("bright_post_sar", "BRIGHTPostSARRGB", "segmentation", "bright-post-sar"),
    "planteur": DatasetEntry("planteur", "PLANTEUR", "segmentation", "planteur"),
    "planteur_loio_guadeloupe": DatasetEntry("planteur", "PLANTEURLOIOGuadeloupe", "segmentation", "planteur"),
    "planteur_loio_martinique": DatasetEntry("planteur", "PLANTEURLOIOMartinique", "segmentation", "planteur"),
    "planteur_loio_guyane": DatasetEntry("planteur", "PLANTEURLOIOGuyane", "segmentation", "planteur"),
    "planteur_loio_reunion": DatasetEntry("planteur", "PLANTEURLOIOReunion", "segmentation", "planteur"),
    "planteur_loio_mayotte": DatasetEntry("planteur", "PLANTEURLOIOMayotte", "segmentation", "planteur"),
    "sen1floods11-s1": DatasetEntry("sen1floods11", "Sen1Floods11S1", "segmentation", "sen1floods11-s1"),
    "sen1floods11-s2": DatasetEntry("sen1floods11", "Sen1Floods11S2", "segmentation", "sen1floods11-s2"),
}
# fmt: on


def _entry(name: str) -> DatasetEntry:
    if name not in _REGISTRY_SPEC:
        available = ", ".join(sorted(_REGISTRY_SPEC))
        raise KeyError(f"Unknown dataset '{name}'. Available: {available}")
    return _REGISTRY_SPEC[name]


def get_bench_dataset_class(name: str) -> type[BenchDataset]:
    """Look up a dataset by name and return its :class:`BenchDataset` class.

    Args:
        name: Dataset identifier (e.g. ``"m-eurosat"``, ``"burn_scars"``).

    Returns:
        The registered :class:`BenchDataset` subclass.

    Raises:
        KeyError: If *name* is not in the registry.
    """
    entry = _entry(name)
    cls: type[BenchDataset] = getattr(
        import_module(f".{entry.module}", __package__), entry.class_name
    )
    if cls.name != name:
        raise RuntimeError(
            f"Registry mismatch: entry '{name}' resolved to {entry.class_name} "
            f"whose declared name is '{cls.name}'."
        )
    return cls


def list_datasets() -> list[str]:
    """Return sorted names of all registered benchmark datasets."""
    return sorted(_REGISTRY_SPEC)


def get_dataset_task(name: str) -> DatasetTask:
    """Return a registered dataset's task without importing its wrapper.

    Raises:
        KeyError: If *name* is not in the registry.
    """
    return _REGISTRY_SPEC[name].task


def download_name(name: str) -> str:
    """Return the dataset name whose download provides *name*."""
    entry = _REGISTRY_SPEC.get(name)
    if entry is None or entry.download in COLLECTIONS:
        return name
    return entry.download


def download_command(name: str) -> str:
    """Return the command that downloads one registered dataset.

    Raises:
        KeyError: If *name* is not in the registry.
    """
    target = _entry(name).download
    if target in COLLECTIONS:
        return f"geo-eval-harness download {target} --datasets {name}"
    return f"geo-eval-harness download {target}"


def collection_datasets(collection: str) -> tuple[str, ...]:
    """Return the datasets one of :data:`COLLECTIONS` provides, in registry order."""
    return tuple(name for name, entry in _REGISTRY_SPEC.items() if entry.download == collection)


def standalone_downloads() -> tuple[str, ...]:
    """Return each download target outside :data:`COLLECTIONS` once, in registry order."""
    targets = (entry.download for entry in _REGISTRY_SPEC.values())
    return tuple(dict.fromkeys(target for target in targets if target not in COLLECTIONS))


class _NormalizeTarget:
    """Sample-level transform that normalizes a pixelwise regression ``mask``."""

    def __init__(
        self,
        normalization: TargetNormalization,
        resize: "_ResizeTransform | None",
        *,
        clip: bool = False,
    ) -> None:
        self.normalization = normalization
        self.resize = resize
        self.clip = clip

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        """Resize the sample when configured, then normalize its float32 target."""
        if self.resize is not None:
            sample = self.resize(sample)
        sample["mask"] = self.normalization.normalize(sample["mask"].float(), clip=self.clip)
        return sample


class _ResizeTransform:
    """Sample-level transform that resizes ``image`` (and ``mask``).

    Categorical masks use ``nearest-exact``, which samples each output pixel at its center, the
    same position that ``bilinear`` and ``bicubic`` (``align_corners=False``) use for the image.
    With ``continuous_target``, regression targets use ``bilinear`` (``align_corners=False``)
    and stay float.

    The sample's ``resized_from`` records the image's ``(height, width)`` before the resize.
    """

    valid_modes = ("area", "bicubic", "bilinear", "nearest")

    def __init__(
        self, image_size: int, interp_mode: str, *, continuous_target: bool = False
    ) -> None:
        if interp_mode not in self.valid_modes:
            raise ValueError(
                f"interpolation must be one of {self.valid_modes}, got {interp_mode!r}."
            )
        self.image_size = image_size
        self.interp_mode = interp_mode
        self.continuous_target = continuous_target
        self.align_corners = False if interp_mode in ("bicubic", "bilinear") else None

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        import torch.nn.functional as F

        image_size = self.image_size
        img: torch.Tensor = sample["image"]
        h, w = img.shape[-2], img.shape[-1]
        sample["resized_from"] = (h, w)
        if h != image_size or w != image_size:
            squeeze_batch = img.ndim == 3
            resize_input = img.unsqueeze(0) if squeeze_batch else img
            img = F.interpolate(
                resize_input,
                size=(image_size, image_size),
                mode=self.interp_mode,
                align_corners=self.align_corners,
            )
            if squeeze_batch:
                img = img.squeeze(0)
            sample["image"] = img
        if "mask" in sample:
            continuous = self.continuous_target
            mask: torch.Tensor = sample["mask"].float()
            h_m, w_m = mask.shape[-2], mask.shape[-1]
            if h_m != image_size or w_m != image_size:
                if mask.ndim == 2:
                    resize_mask = mask.unsqueeze(0).unsqueeze(0)
                    squeeze_dims = 2
                elif mask.ndim == 3:
                    resize_mask = mask.unsqueeze(0)
                    squeeze_dims = 1
                else:
                    resize_mask = mask
                    squeeze_dims = 0
                mask = F.interpolate(
                    resize_mask,
                    size=(image_size, image_size),
                    mode="bilinear" if continuous else "nearest-exact",
                    align_corners=False if continuous else None,
                )
                for _ in range(squeeze_dims):
                    mask = mask.squeeze(0)
                if not continuous:
                    mask = mask.long()
                sample["mask"] = mask
        return sample


def _make_loader(
    ds: "Dataset[Any]", *, batch_size: int, shuffle: bool, num_workers: int
) -> "DataLoader[Any]":
    import torch
    from torch.utils.data import DataLoader

    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def get_datasets(  # noqa: PLR0913 - public dataset loading options.
    dataset_name: str = "m-forestnet",
    partition_name: str = "default",
    batch_size: int = 32,
    *,
    return_val: bool = False,
    num_workers: int = 8,
    image_size: int | None = None,
    interpolation: str = "bilinear",
    bands: "str | Iterable[str] | None" = "rgb",
    time_steps: int | None = None,
    shuffle_train: bool = True,
    clip_targets: bool = False,
) -> tuple[Any, ...]:
    """Load benchmark dataset splits and dataloaders.

    Datasets always emit raw float32 values; per-channel normalization is
    the model's responsibility (see :class:`~geo_eval_harness.models.interface.BenchModel`).
    Pixelwise regression targets are normalized with the dataset's ``target_normalization``.

    Args:
        dataset_name: Identifier registered in ``_REGISTRY_SPEC``.
        partition_name: Training partition name. A non-default value requires
            :attr:`~.base.BenchDataset.supports_partitions`.
        batch_size: Batch size for the returned dataloaders.
        return_val: If ``True``, also return a validation dataloader.
        num_workers: Number of dataloader worker processes.
        image_size: If set, resize images and targets to this square size at sample time.
            Categorical masks use ``nearest-exact``; continuous targets use ``bilinear``.
        interpolation: Resize interpolation for images (``"area"``, ``"bicubic"``,
            ``"bilinear"``, ``"nearest"``).
        bands: ``"rgb"`` (use the dataset's ``rgb_bands``), ``"all"`` /
            ``None`` (load all bands), or an explicit iterable of band names.
        time_steps: Number of acquisition dates per sample.  Only accepted by
            multi-temporal wrappers (PASTIS, PLANTEUR); ``None`` keeps each dataset's
            own default.
        shuffle_train: If ``False``, the training loader keeps the dataset order.
        clip_targets: Clamp pixelwise regression training targets to the dataset's
            ``target_normalization`` range. Validation and test targets are never clipped.

    Returns:
        Either ``(train_dataset, train_loader, test_loader)`` or, when
        ``return_val=True``, ``(train_dataset, train_loader, val_loader,
        test_loader)``.

    Raises:
        KeyError: If ``dataset_name`` is not registered.
        ValueError: If the dataset does not support the requested partition, or
            ``clip_targets`` is set for a dataset that is not pixelwise regression.
        FileNotFoundError: If a required dataset file is missing.
    """
    from torchgeo.datasets import DatasetNotFoundError

    cls = get_bench_dataset_class(dataset_name)
    bench = cls()

    if partition_name != "default" and not bench.supports_partitions:
        raise ValueError(
            f"Dataset {dataset_name!r} supports only the default partition, got {partition_name!r}."
        )

    regression = bench.task == "pixelwise_regression"
    if clip_targets and not regression:
        raise ValueError(
            f"clip_targets requires a pixelwise regression dataset, got {dataset_name!r}."
        )

    specs = bench.resolve_band_specs("all" if bands is None else bands)
    resize = (
        _ResizeTransform(image_size, interpolation, continuous_target=regression)
        if image_size is not None
        else None
    )
    transform = _NormalizeTarget(bench.target_normalization, resize) if regression else resize
    train_transform = (
        _NormalizeTarget(bench.target_normalization, resize, clip=clip_targets)
        if regression
        else resize
    )

    common: dict[str, Any] = {"bands": tuple(spec.name for spec in specs)}
    if time_steps is not None:
        # Only multi-temporal wrappers accept a time axis.
        common["time_steps"] = time_steps
    try:
        train_ds = bench.get_dataset(
            "train", partition=partition_name, transform=train_transform, **common
        )
        val_ds = bench.get_dataset("val", partition="default", transform=transform, **common)
        test_ds = bench.get_dataset("test", partition="default", transform=transform, **common)
    except (
        FileNotFoundError,
        DatasetNotFoundError,
    ) as error:  # allow-except: add download command.
        raise MissingDatasetError(
            f"Required files for {dataset_name!r} are missing. Run `{download_command(dataset_name)}`."
        ) from error

    train_loader = _make_loader(
        train_ds, batch_size=batch_size, shuffle=shuffle_train, num_workers=num_workers
    )
    val_loader = _make_loader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = _make_loader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    if return_val:
        return train_ds, train_loader, val_loader, test_loader
    return train_ds, train_loader, test_loader


__all__ = [
    "get_bench_dataset_class",
    "get_dataset_task",
    "get_datasets",
    "list_datasets",
]
