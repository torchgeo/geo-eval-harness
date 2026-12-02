"""A registered pixelwise-regression dataset for runner and resume tests without real data."""

import sys
from collections.abc import Callable
from types import ModuleType
from typing import ClassVar

import pytest
from torch.utils.data import Dataset

from geo_eval_harness.datasets import loading
from geo_eval_harness.datasets.base import BandSpec, BenchDataset, DatasetTask, aerial_rgb_bands

TOY_REGRESSION = "toy-regression"


class ToyRegression(BenchDataset):
    """Three-band dataset whose targets are divided by ``target_scale``; never loads samples."""

    name = TOY_REGRESSION
    data_dir = TOY_REGRESSION
    task: DatasetTask = "pixelwise_regression"
    num_classes = 1
    target_scale = 10.0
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
        raise AssertionError("Tests patch get_datasets instead of loading samples.")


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
