"""A registered pixelwise-regression dataset for runner, loader, and resume tests."""

import sys
from collections.abc import Callable
from types import ModuleType
from typing import Any, ClassVar

import pytest
import torch
from torch.utils.data import Dataset

from geo_eval_harness.datasets import loading
from geo_eval_harness.datasets.base import (
    BandSpec,
    BenchDataset,
    DatasetTask,
    TargetNormalization,
    aerial_rgb_bands,
)

TOY_REGRESSION = "toy-regression"


class _ConstantTargets(Dataset[dict[str, Any]]):
    """Blank 8 x 8 images whose target is the sample index in every pixel."""

    def __init__(self, length: int, transform: Callable | None) -> None:
        self.length = length
        self.transform = transform

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = {"image": torch.zeros(3, 8, 8), "mask": torch.full((8, 8), float(index))}
        return self.transform(sample) if self.transform is not None else sample


class ToyRegression(BenchDataset):
    """Three-band dataset with min-max scaled and z-scored constant targets."""

    name = TOY_REGRESSION
    data_dir = TOY_REGRESSION
    task: DatasetTask = "pixelwise_regression"
    num_classes = 1
    target_normalization: ClassVar[TargetNormalization] = TargetNormalization(
        minimum=0.0, maximum=8.0, mean=0.25, std=1.25
    )
    bands: ClassVar[list[BandSpec]] = aerial_rgb_bands((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    rgb_bands: ClassVar[list[str]] = ["red", "green", "blue"]
    split_sizes: ClassVar[dict[str, int]] = {"train": 8, "val": 4, "test": 4}

    def get_dataset(
        self,
        split: str,
        *,
        partition: str = "default",
        bands: tuple[str, ...] | None = None,
        transform: Callable | None = None,
    ) -> Dataset:
        return _ConstantTargets(self.split_sizes[split], transform)


def register_toy_regression(monkeypatch: pytest.MonkeyPatch) -> type[BenchDataset]:
    """Register :class:`ToyRegression` under :data:`TOY_REGRESSION` for one test."""
    module = ModuleType("geo_eval_harness.datasets._toy_regression")
    module.ToyRegression = ToyRegression
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setitem(
        loading._REGISTRY_SPEC,
        TOY_REGRESSION,
        loading.DatasetEntry(
            "_toy_regression", "ToyRegression", "pixelwise_regression", TOY_REGRESSION
        ),
    )
    return ToyRegression
