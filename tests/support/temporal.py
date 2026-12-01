"""A tiny in-memory series segmentation dataset and series encoders for temporal run tests."""

import sys
from datetime import date
from types import ModuleType
from typing import ClassVar

import pytest
import torch
from torch import nn
from torch.utils.data import Dataset

from geo_eval_harness.datasets import loading
from geo_eval_harness.datasets.base import BandSpec, BenchDataset
from geo_eval_harness.models.interface import BenchModel
from geo_eval_harness.temporal.series import TemporalSeries

#: Toy series dataset name, label of its void pixels, and its split sizes.
TOY_SERIES = "toy-series"
TOY_VOID = 2
TOY_SIZES = {"train": 8, "val": 4, "test": 4}
_SIZE = 8
_DATES = (
    date(2019, 2, 10),
    date(2019, 4, 3),
    date(2019, 6, 20),
    date(2019, 8, 1),
    date(2019, 11, 9),
)
_SPLIT_SEEDS = {"train": 0, "val": 1, "test": 2}


class _SeriesList(Dataset):
    def __init__(self, items: list[TemporalSeries]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> TemporalSeries:
        return self.items[index]


def _series(generator: torch.Generator, index: int) -> TemporalSeries:
    """Return one sample whose two classes differ in both bands; its corner is void."""
    columns = torch.arange(_SIZE).expand(_SIZE, _SIZE)
    mask = (columns >= (2 + index % 4)).long()
    mask[:2, :2] = TOY_VOID
    signal = 1000.0 + 3000.0 * (mask == 1).float()
    noise = torch.rand(len(_DATES), 2, _SIZE, _SIZE, generator=generator) * 200
    frames = signal.expand(len(_DATES), 2, _SIZE, _SIZE) + noise
    return TemporalSeries(
        frames=frames,
        doy=torch.tensor([d.timetuple().tm_yday for d in _DATES]),
        year=torch.tensor([d.year for d in _DATES]),
        frame_valid=torch.ones(len(_DATES), dtype=torch.bool),
        mask=mask,
    )


class ToySeriesDataset(BenchDataset):
    """A two-band, three-class series segmentation dataset; class 2 is void."""

    name = TOY_SERIES
    task = "segmentation"
    num_classes = 3
    supports_series = True
    void_class = TOY_VOID
    rgb_bands: ClassVar[list[str]] = ["b04", "b08"]
    split_sizes: ClassVar[dict[str, int]] = TOY_SIZES
    bands: ClassVar[list[BandSpec]] = [
        BandSpec("s2", "b04", "B04", mean=2500.0, std=1500.0, min=0, max=5000, wavelength_um=0.665),
        BandSpec("s2", "b08", "B08", mean=2500.0, std=1500.0, min=0, max=5000, wavelength_um=0.842),
    ]

    def get_dataset(self, split: str, **_kwargs: object) -> Dataset:
        raise AssertionError("Temporal runs read series only")

    def get_series_dataset(
        self,
        split: str,
        *,
        bands: tuple[str, ...] | None = None,
        partition: str = "default",
        cloud_mask: bool = False,
    ) -> Dataset:
        assert bands in (None, ("b04", "b08"))
        assert partition == "default"
        assert not cloud_mask
        generator = torch.Generator().manual_seed(_SPLIT_SEEDS[split])
        return _SeriesList([_series(generator, index) for index in range(TOY_SIZES[split])])


class ToyClassificationDataset(ToySeriesDataset):
    """A classification dataset that provides series, for rejection tests."""

    name = "toy-series-classification"
    task = "classification"


@pytest.fixture
def toy_series_dataset(monkeypatch: pytest.MonkeyPatch) -> type[BenchDataset]:
    """Register the toy datasets under importable module names for the duration of a test."""
    module = ModuleType("geo_eval_harness.datasets._toy_series")
    module.ToySeriesDataset = ToySeriesDataset  # type: ignore[attr-defined]
    module.ToyClassificationDataset = ToyClassificationDataset  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, module.__name__, module)
    for cls in (ToySeriesDataset, ToyClassificationDataset):
        monkeypatch.setitem(
            loading._REGISTRY_SPEC,
            cls.name,
            loading.DatasetEntry("_toy_series", cls.__name__, cls.task, cls.name),
        )
    return ToySeriesDataset


class _Counted:
    """Count constructions and encoder calls per class."""

    constructed: ClassVar[int] = 0
    calls: ClassVar[int] = 0

    @classmethod
    def reset(cls) -> None:
        cls.constructed = 0
        cls.calls = 0


class ToyConvModel(BenchModel, _Counted):
    """A single-image backbone with one 1x1 convolution hooked as ``conv``."""

    def __init__(self, bands: list[BandSpec], normalization: str = "bandspec_zscore") -> None:
        super().__init__(bands=bands, normalization=normalization)
        type(self).constructed += 1
        self.conv = nn.Conv2d(len(bands), 4, kernel_size=1)

    def _forward_patch_features(self, images: torch.Tensor) -> torch.Tensor:
        type(self).calls += 1
        return self.conv(images).mean(dim=(-2, -1))


class ToyFusedModel(BenchModel, _Counted):
    """A native series encoder that averages a 1x1 convolution over valid frames."""

    supports_series: ClassVar[bool] = True
    fuses_time: ClassVar[bool] = True
    embed_dim = 4

    def __init__(self, bands: list[BandSpec], normalization: str = "bandspec_zscore") -> None:
        super().__init__(bands=bands, normalization=normalization)
        type(self).constructed += 1
        self.conv = nn.Conv2d(len(bands), self.embed_dim, kernel_size=1)

    def _forward_patch_features(self, images: torch.Tensor) -> torch.Tensor:
        return self.conv(images).mean(dim=(-2, -1))

    def encode_series(
        self,
        frames: torch.Tensor,
        *,
        doy: torch.Tensor,
        year: torch.Tensor,
        frame_valid: torch.Tensor,
        pixel_valid: torch.Tensor | None,
    ) -> torch.Tensor:
        type(self).calls += 1
        maps = self.conv(self.normalize_inputs(frames.flatten(0, 1))).unflatten(0, frames.shape[:2])
        weights = frame_valid[:, :, None, None, None].float()
        return ((maps * weights).sum(1) / weights.sum(1).clamp(min=1)).unsqueeze(1)


def reset_counters() -> None:
    """Reset the construction and call counters of the toy models."""
    for cls in (ToyConvModel, ToyFusedModel):
        cls.reset()
