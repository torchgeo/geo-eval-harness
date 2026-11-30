"""Dataset registry, band selection, resizing, and split dataloaders.

Wrapper modules and torch load only when needed; listing datasets does not import them.
"""

import logging
from importlib import import_module
from typing import TYPE_CHECKING, Literal

from ..errors import MissingDatasetError
from .base import BenchDataset

if TYPE_CHECKING:
    from collections.abc import Iterable

    import torch
    from torch.utils.data import DataLoader, Dataset

logger = logging.getLogger(__name__)


# Store (submodule, class name, task) so catalogs need no wrapper imports.
_REGISTRY_SPEC: dict[str, tuple[str, str, Literal["classification", "segmentation"]]] = {
    # V1 classification
    "m-eurosat": ("m_eurosat", "MEurosat", "classification"),
    "m-forestnet": ("m_forestnet", "MForestnet", "classification"),
    "m-so2sat": ("m_so2sat", "MSo2Sat", "classification"),
    "m-pv4ger": ("m_pv4ger", "MPv4ger", "classification"),
    "m-brick-kiln": ("m_brick_kiln", "MBrickKiln", "classification"),
    "m-bigearthnet": ("m_bigearthnet", "MBigEarthNet", "classification"),
    # V2 classification
    "benv2": ("benv2", "BENV2", "classification"),
    "treesatai": ("treesatai", "TreeSatAI", "classification"),
    "so2sat": ("so2sat", "So2Sat", "classification"),
    "forestnet": ("forestnet", "Forestnet", "classification"),
    # V2 segmentation
    "caffe": ("caffe", "CaFFe", "segmentation"),
    "burn_scars": ("burn_scars", "BurnScars", "segmentation"),
    "cloudsen12": ("cloudsen12", "CloudSEN12", "segmentation"),
    "dynamic_earthnet": ("dynamic_earthnet", "DynamicEarthNet", "segmentation"),
    "flair2": ("flair2", "FLAIR2", "segmentation"),
    "fotw": ("fotw", "FieldsOfTheWorld", "segmentation"),
    "kuro_siwo": ("kuro_siwo", "KuroSiwo", "segmentation"),
    "pastis": ("pastis", "PASTIS", "segmentation"),
    "spacenet2": ("spacenet2", "SpaceNet2", "segmentation"),
    "spacenet7": ("spacenet7", "SpaceNet7", "segmentation"),
    # torchgeo datasets
    "eurosat": ("eurosat", "EuroSAT", "classification"),
    "eurosat-spatial": ("eurosat", "EuroSATSpatial", "classification"),
    "resisc45": ("resisc45", "RESISC45", "classification"),
    "ucmerced": ("ucmerced", "UCMerced", "classification"),
    # other classification
    "eurosat-sar": ("eurosat_sar", "EuroSATSAR", "classification"),
    "eurosat-sar-spatial": ("eurosat_sar", "EuroSATSARSpatial", "classification"),
    "aid": ("aid", "AID", "classification"),
    "infrabench-cls": ("infrabench_cls", "InfraBenchCLS", "classification"),
    "eurosat-l": ("landsatbench", "EuroSATL", "classification"),
    "eurosat-l-spatial": ("landsatbench", "EuroSATLSpatial", "classification"),
    "bigearthnet-l": ("landsatbench", "BigEarthNetL", "classification"),
    "lc100-l": ("landsatbench", "LC100L", "classification"),
    # other segmentation
    "hotosm_buildings": ("hotosm_buildings", "HOTOSMBuildings", "segmentation"),
    "openearthmap-sar": ("openearthmap_sar", "OpenEarthMapSAR", "segmentation"),
    "open_cities": ("open_cities", "OpenCities", "segmentation"),
    "loveda": ("loveda", "LoveDA", "segmentation"),
    "levir-cd-post": ("levir_cd_post", "LEVIRCDPost", "segmentation"),
    "sen1floods11-s1": ("sen1floods11", "Sen1Floods11S1", "segmentation"),
    "sen1floods11-s2": ("sen1floods11", "Sen1Floods11S2", "segmentation"),
    "bright-post-sar": ("bright_post_sar", "BRIGHTPostSAR", "segmentation"),
    "oscd-post": ("oscd_post", "OSCDPost", "segmentation"),
    "bright-post-sar-rgb": ("bright_post_sar", "BRIGHTPostSARRGB", "segmentation"),
    "planteur": ("planteur", "PLANTEUR", "segmentation"),
    "planteur_loio_guadeloupe": ("planteur", "PLANTEURLOIOGuadeloupe", "segmentation"),
    "planteur_loio_martinique": ("planteur", "PLANTEURLOIOMartinique", "segmentation"),
    "planteur_loio_guyane": ("planteur", "PLANTEURLOIOGuyane", "segmentation"),
    "planteur_loio_reunion": ("planteur", "PLANTEURLOIOReunion", "segmentation"),
    "planteur_loio_mayotte": ("planteur", "PLANTEURLOIOMayotte", "segmentation"),
}


def get_bench_dataset_class(name: str) -> type[BenchDataset]:
    """Look up a dataset by name and return its :class:`BenchDataset` class.

    Args:
        name: Dataset identifier (e.g. ``"m-eurosat"``, ``"burn_scars"``).

    Returns:
        The registered :class:`BenchDataset` subclass.

    Raises:
        KeyError: If *name* is not in the registry.
    """
    if name not in _REGISTRY_SPEC:
        available = ", ".join(sorted(_REGISTRY_SPEC))
        raise KeyError(f"Unknown dataset '{name}'. Available: {available}")
    module_name, class_name, _ = _REGISTRY_SPEC[name]
    cls: type[BenchDataset] = getattr(import_module(f".{module_name}", __package__), class_name)
    if cls.name != name:
        raise RuntimeError(
            f"Registry mismatch: entry '{name}' resolved to {class_name} "
            f"whose declared name is '{cls.name}'."
        )
    return cls


def list_datasets() -> list[str]:
    """Return sorted names of all registered benchmark datasets."""
    return sorted(_REGISTRY_SPEC)


def get_dataset_task(name: str) -> Literal["classification", "segmentation"]:
    """Return a registered dataset's task without importing its wrapper.

    Raises:
        KeyError: If *name* is not in the registry.
    """
    return _REGISTRY_SPEC[name][2]


def download_name(name: str) -> str:
    """Return the dataset name whose download provides *name*."""
    if name == "bright-post-sar-rgb":
        return "bright-post-sar"
    if name in {"eurosat-spatial", "eurosat-l-spatial", "eurosat-sar-spatial"}:
        return name.removesuffix("-spatial")
    if name.startswith("planteur_loio_") and name in _REGISTRY_SPEC:
        return "planteur"
    return name


def download_command(name: str) -> str:
    """Return the command that downloads one registered dataset."""
    name = download_name(name)
    if name.startswith("m-"):
        return f"geo-eval-harness download geobench_v1 --datasets {name}"
    if name in {
        "eurosat",
        "eurosat-sar",
        "resisc45",
        "ucmerced",
        "aid",
        "infrabench-cls",
        "eurosat-l",
        "bigearthnet-l",
        "lc100-l",
        "hotosm_buildings",
        "openearthmap-sar",
        "open_cities",
        "loveda",
        "levir-cd-post",
        "sen1floods11-s1",
        "sen1floods11-s2",
        "bright-post-sar",
        "oscd-post",
        "planteur",
    }:
        return f"geo-eval-harness download {name}"
    return f"geo-eval-harness download geobench_v2 --datasets {name}"


class _ResizeTransform:
    """Sample-level transform that resizes ``image`` (and ``mask``).

    Masks use ``nearest-exact``, which samples each output pixel at its centre, the same
    position that ``bilinear`` and ``bicubic`` (``align_corners=False``) use for the image.

    The sample's ``resized_from`` records the image's ``(height, width)`` before the resize.
    """

    valid_modes = ("area", "bicubic", "bilinear", "nearest")

    def __init__(self, image_size: int, interp_mode: str) -> None:
        if interp_mode not in self.valid_modes:
            raise ValueError(
                f"interpolation must be one of {self.valid_modes}, got {interp_mode!r}."
            )
        self.image_size = image_size
        self.interp_mode = interp_mode
        self.align_corners = False if interp_mode in ("bicubic", "bilinear") else None

    def __call__(self, sample: dict) -> dict:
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
                    mode="nearest-exact",
                )
                for _ in range(squeeze_dims):
                    mask = mask.squeeze(0)
                mask = mask.long()
                sample["mask"] = mask
        return sample


def _make_loader(
    ds: "Dataset", *, batch_size: int, shuffle: bool, num_workers: int
) -> "DataLoader":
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
) -> tuple:
    """Load benchmark dataset splits and dataloaders.

    Datasets always emit raw float32 values; per-channel normalization is
    the model's responsibility (see :class:`~geo_eval_harness.models.interface.BenchModel`).

    Args:
        dataset_name: Identifier registered in ``_REGISTRY_SPEC``.
        partition_name: Training partition name. A non-default value requires
            :attr:`~.base.BenchDataset.supports_partitions`.
        batch_size: Batch size for the returned dataloaders.
        return_val: If ``True``, also return a validation dataloader.
        num_workers: Number of dataloader worker processes.
        image_size: If set, resize images (and masks, with ``nearest-exact``) to this
            square size at sample time.
        interpolation: Resize interpolation for images (``"area"``, ``"bicubic"``,
            ``"bilinear"``, ``"nearest"``).
        bands: ``"rgb"`` (use the dataset's ``rgb_bands``), ``"all"`` /
            ``None`` (load all bands), or an explicit iterable of band names.
        time_steps: Number of acquisition dates per sample.  Only accepted by
            multi-temporal wrappers (PASTIS, PLANTEUR); ``None`` keeps each dataset's
            own default.
        shuffle_train: If ``False``, the training loader keeps the dataset order.

    Returns:
        Either ``(train_dataset, train_loader, test_loader)`` or, when
        ``return_val=True``, ``(train_dataset, train_loader, val_loader,
        test_loader)``.

    Raises:
        KeyError: If ``dataset_name`` is not registered.
        ValueError: If the dataset does not support the requested partition.
        FileNotFoundError: If a required dataset file is missing.
    """
    from torchgeo.datasets import DatasetNotFoundError

    cls = get_bench_dataset_class(dataset_name)
    bench = cls()

    if partition_name != "default" and not bench.supports_partitions:
        raise ValueError(
            f"Dataset {dataset_name!r} supports only the default partition, got {partition_name!r}."
        )

    if bands == "rgb":
        bands_tuple: tuple[str, ...] | None = tuple(bench.rgb_bands)
    elif bands == "all" or bands is None:
        bands_tuple = None
    elif isinstance(bands, str):
        raise ValueError(
            f"Invalid bands parameter: {bands!r}. Use 'rgb', 'all', None, "
            "or an iterable of band names."
        )
    else:
        bands_tuple = tuple(bands)

    transform = _ResizeTransform(image_size, interpolation) if image_size is not None else None

    common: dict = {"bands": bands_tuple, "transform": transform}
    if time_steps is not None:
        # Only multi-temporal wrappers accept a time axis.
        common["time_steps"] = time_steps
    try:
        train_ds = bench.get_dataset("train", partition=partition_name, **common)
        val_ds = bench.get_dataset("val", partition="default", **common)
        test_ds = bench.get_dataset("test", partition="default", **common)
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
