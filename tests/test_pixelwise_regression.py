"""Numerical, caching, and runner contracts for dense pixelwise regression."""

import json
from pathlib import Path
from unittest import mock

import pandas as pd
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

from geo_eval_harness.config.presets import merge_settings
from geo_eval_harness.config.run import RunConfig
from geo_eval_harness.config.schema import SegmentationConfig
from geo_eval_harness.datasets import TargetNormalization, get_datasets
from geo_eval_harness.datasets.sample_cache import cache_loader
from geo_eval_harness.main import main
from geo_eval_harness.results import bootstrap_rmse
from geo_eval_harness.segmentation_probe import GPUTensorCache
from geo_eval_harness.segmentation_task import (
    PixelwiseRegressionSolver,
    build_seg_probe_and_solver,
)
from tests.support.regression import TOY_REGRESSION, ToyRegression, register_toy_regression
from tests.support.runner import _chainable_model_mock, _compose_cfg, _resume_row


@pytest.fixture(autouse=True)
def _toy_regression(monkeypatch: pytest.MonkeyPatch) -> None:
    register_toy_regression(monkeypatch)


class _SpatialBackbone(nn.Module):
    num_channels = 3

    def __init__(self) -> None:
        super().__init__()
        self.layer = nn.Conv2d(3, 4, kernel_size=1)
        self.effective_normalization = "bandspec_zscore"

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.layer(images)


class _RegressionDataset(Dataset):
    def __init__(self, size: int, value: float = 0.25) -> None:
        self.images = torch.zeros(size, 3, 8, 8)
        self.targets = torch.full((size, 8, 8), value)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {"image": self.images[index], "mask": self.targets[index]}


def _loaders() -> tuple[_RegressionDataset, DataLoader, DataLoader, DataLoader]:
    datasets = [_RegressionDataset(8, 0.25), _RegressionDataset(4, 0.5), _RegressionDataset(4, 1.0)]
    loaders = [DataLoader(ds, batch_size=2) for ds in datasets]
    return datasets[0], *loaders


def _config(output: Path, overrides: dict | None = None) -> RunConfig:
    return _compose_cfg(
        output,
        overrides=merge_settings(
            {
                "datasets": [TOY_REGRESSION],
                "segmentation": {
                    "cache_features": True,
                    "head": "fpn",
                    "layers": ["layer"],
                    "epochs": 2,
                    "batch_size": 2,
                },
            },
            overrides or {},
        ),
    )


def test_cached_targets_stay_float_and_pool_denormalized_rmse() -> None:
    config = SegmentationConfig(layers=["layer"], head="linear", scheduler="none")
    normalization = TargetNormalization(minimum=2.0, maximum=4.0, mean=0.5, std=5.0)
    probe, solver = build_seg_probe_and_solver(
        _SpatialBackbone(), 1, config, torch.device("cpu"), target_normalization=normalization
    )
    assert isinstance(solver, PixelwiseRegressionSolver)
    for parameter in probe.head.parameters():
        nn.init.zeros_(parameter)

    images = torch.zeros(2, 3, 8, 8)
    targets = torch.stack([torch.full((8, 8), 0.25), torch.full((8, 8), 1.75)])
    loader = DataLoader(TensorDataset(images, targets), batch_size=2)

    cache = probe.extract_segmentation_features(loader, cache_dtype=torch.float32)
    assert cache.masks.dtype == torch.float32
    metrics, per_image = solver.evaluate_cached(cache, batch_size=2, collect_confusions=True)
    torch.testing.assert_close(per_image, torch.tensor([6.25, 306.25], dtype=torch.float64))
    assert metrics["RMSE"] == pytest.approx(12.5)


def test_target_normalization_min_max_scales_then_z_scores_and_inverts() -> None:
    normalization = TargetNormalization(minimum=0.0, maximum=255.0, mean=0.5, std=0.25)
    target = torch.tensor([0.0, 127.5, 255.0], dtype=torch.float64)
    normalized = normalization.normalize(target)

    torch.testing.assert_close(normalized, torch.tensor([-2.0, 0.0, 2.0], dtype=torch.float64))
    torch.testing.assert_close(normalization.denormalize(normalized), target)
    assert normalization.scale == pytest.approx(63.75)
    clipped = normalization.normalize(torch.tensor([-10.0, 300.0]), clip=True)
    torch.testing.assert_close(clipped, torch.tensor([-2.0, 2.0]))
    with pytest.raises(ValueError, match="maximum must exceed"):
        TargetNormalization(minimum=1.0, maximum=1.0)
    with pytest.raises(ValueError, match="standard deviation"):
        TargetNormalization(std=0.0)


@pytest.mark.parametrize("image_size", [None, 4])
def test_get_datasets_normalizes_regression_targets(image_size: int | None) -> None:
    _, train_loader, _ = get_datasets(
        TOY_REGRESSION, batch_size=8, num_workers=0, image_size=image_size, shuffle_train=False
    )
    masks = next(iter(train_loader))["mask"]

    assert masks.dtype == torch.float32
    assert masks.shape[-1] == (image_size or 8)
    expected = ToyRegression.target_normalization.normalize(torch.arange(8.0))
    torch.testing.assert_close(masks.mean(dim=(1, 2)), expected)


def test_clip_targets_clamps_only_training_targets(monkeypatch: pytest.MonkeyPatch) -> None:
    normalization = TargetNormalization(maximum=2.0)
    monkeypatch.setattr(ToyRegression, "target_normalization", normalization)
    _, train_loader, val_loader, _ = get_datasets(
        TOY_REGRESSION,
        batch_size=8,
        num_workers=0,
        shuffle_train=False,
        return_val=True,
        clip_targets=True,
    )

    train = next(iter(train_loader))["mask"].mean(dim=(1, 2))
    val = next(iter(val_loader))["mask"].mean(dim=(1, 2))
    torch.testing.assert_close(train, torch.tensor([0.0, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]))
    torch.testing.assert_close(val, torch.tensor([0.0, 0.5, 1.0, 1.5]))
    assert SegmentationConfig(clip_targets=True).method_name("pixelwise_regression") == (
        "reg-fpn-clip"
    )
    with pytest.raises(ValueError, match="clip_targets requires a pixelwise regression"):
        get_datasets("burn_scars", clip_targets=True)


@pytest.mark.parametrize("mode", ["disk", "host", "gpu"])
def test_sample_cache_preserves_float_regression_targets(tmp_path: Path, mode: str) -> None:
    loader = DataLoader(_RegressionDataset(4, value=0.75), batch_size=2, shuffle=False)
    cached = cache_loader(
        loader,
        mode=mode,
        identity={"dataset": TOY_REGRESSION, "split": "val"},
        cache_dir=tmp_path,
        device=torch.device("cpu"),
        num_workers=0,
    )
    batch = next(iter(cached))
    assert batch["mask"].dtype == torch.float32
    torch.testing.assert_close(batch["mask"], torch.full((2, 8, 8), 0.75))


def test_regression_validation_rejects_invalid_channels_shapes_and_sweeps() -> None:
    config = SegmentationConfig(layers=["layer"], head="linear")
    probe, solver = build_seg_probe_and_solver(
        _SpatialBackbone(),
        1,
        config,
        torch.device("cpu"),
        target_normalization=TargetNormalization(),
    )
    with pytest.raises(ValueError, match="one output channel"):
        PixelwiseRegressionSolver(probe, num_classes=2)
    with pytest.raises(ValueError, match="predictions shaped"):
        solver.criterion(torch.zeros(1, 2, 4, 4), torch.zeros(1, 4, 4))
    with pytest.raises(ValueError, match="does not match target shape"):
        solver.criterion(torch.zeros(1, 1, 4, 4), torch.zeros(1, 3, 3))
    sweep_cfg = SegmentationConfig(
        layers=["layer"], head="patch_linear", sweep_learning_rates=[1e-3, 1e-2]
    )
    with pytest.raises(ValueError, match="probe sweeps"):
        build_seg_probe_and_solver(
            _SpatialBackbone(),
            1,
            sweep_cfg,
            torch.device("cpu"),
            target_normalization=TargetNormalization(),
        )


@pytest.mark.parametrize("cached", [False, True])
def test_regression_minimizes_val_rmse_restores_best_epoch_and_skips_singleton_tail(
    *, cached: bool
) -> None:
    config = SegmentationConfig(
        layers=["layer"],
        head="upernet",
        scheduler="none",
        learning_rate=0.1,
        weight_decay=0.03,
        amp="off",
        cache_dtype="float32",
        early_stopping_patience=1,
    )
    probe, solver = build_seg_probe_and_solver(
        _SpatialBackbone(),
        1,
        config,
        torch.device("cpu"),
        target_normalization=TargetNormalization(std=10.0),
    )
    for parameter in probe.head.parameters():
        nn.init.zeros_(parameter)
    assert probe.head.min_train_batch_size == 2
    assert solver.optimizer.param_groups[0]["weight_decay"] == 0.03
    assert not solver.amp

    # Train moves predictions toward 1.0 while val targets are 0.0, so epoch 1 has lowest val RMSE.
    train = DataLoader(TensorDataset(torch.zeros(3, 3, 8, 8), torch.ones(3, 8, 8)), batch_size=2)
    val = DataLoader(TensorDataset(torch.zeros(2, 3, 8, 8), torch.zeros(2, 8, 8)), batch_size=2)
    states: list[list[torch.Tensor]] = []

    def record(_epoch) -> None:
        states.append([p.detach().clone() for p in probe.head.parameters()])

    if cached:
        train_cache = probe.extract_segmentation_features(train, cache_dtype=torch.float32)
        val_cache = probe.extract_segmentation_features(val, cache_dtype=torch.float32)
        selected = solver.fit_cached(
            train_cache, val_cache, batch_size=2, epochs=4, verbose=False, on_epoch=record
        )
        metrics = solver.evaluate_cached(val_cache)
    else:
        selected = solver.fit(train, val, epochs=4, verbose=False, on_epoch=record)
        metrics = solver.evaluate(val)

    assert solver.best_epoch == 1
    assert len(states) == 2
    assert solver.epoch_history[-1].skipped_batches == 1
    last = solver.epoch_history[-1]
    assert last.train_rmse == pytest.approx(last.train_loss**0.5 * 10.0)
    assert solver.epoch_history[-1].train_miou is None
    assert solver.val_history == [r.val_rmse for r in solver.epoch_history]
    assert selected == pytest.approx(metrics["RMSE"])
    for actual, expected in zip(probe.head.parameters(), states[0], strict=True):
        torch.testing.assert_close(actual, expected)
    assert any(
        not torch.equal(first, last) for first, last in zip(states[0], states[-1], strict=True)
    )


def test_regression_amp_off_preserves_cached_float32(monkeypatch: pytest.MonkeyPatch) -> None:
    config = SegmentationConfig(layers=["layer"], head="linear", amp="off", cache_dtype="float32")
    probe, solver = build_seg_probe_and_solver(
        _SpatialBackbone(),
        1,
        config,
        torch.device("cpu"),
        target_normalization=TargetNormalization(),
    )
    cache = probe.extract_segmentation_features(
        DataLoader(TensorDataset(torch.zeros(2, 3, 8, 8), torch.full((2, 8, 8), 0.25))),
        cache_dtype=torch.float32,
    )
    original = GPUTensorCache.from_cached
    seen: list[tuple[bool, torch.dtype]] = []

    def transfer(c, device, *, amp=True, target_dtype=torch.long):
        result = original(c, device, amp=amp, target_dtype=target_dtype)
        seen.append((amp, result.masks.dtype))
        assert result.layer_tensors[0].dtype == torch.float32
        return result

    monkeypatch.setattr(GPUTensorCache, "from_cached", transfer)
    solver.fit_cached(cache, cache, epochs=1, verbose=False)
    solver.evaluate_cached(cache)
    assert seen == [(False, torch.float32)] * 3


def test_bootstrap_rmse_contract() -> None:
    assert bootstrap_rmse(torch.tensor([100.0, 400.0]), n_boot=200, seed=7) == pytest.approx(
        (10.0, 20.0)
    )
    assert torch.isnan(torch.tensor(bootstrap_rmse(torch.tensor([10.0]), n_boot=0))).all()
    with pytest.raises(ValueError, match="at least one value"):
        bootstrap_rmse(torch.tensor([]))


@pytest.mark.parametrize("cached", [True, False])
def test_runner_records_rmse_setup_and_epoch_metrics(tmp_path: Path, *, cached: bool) -> None:
    output = tmp_path / "out.csv"
    curves = tmp_path / "epochs.jsonl"
    cfg = _config(
        output,
        {
            "segmentation": {"cache_features": cached, "cache_dtype": "float32", "amp": "off"},
            "output": {"epoch_metrics": str(curves)},
        },
    )

    with (
        mock.patch("geo_eval_harness.main.get_datasets", return_value=_loaders()),
        mock.patch(
            "geo_eval_harness.main.instantiate_dataset_model", return_value=_SpatialBackbone()
        ),
    ):
        main(cfg)

    row = pd.read_csv(output).iloc[0]
    assert row["dataset"] == TOY_REGRESSION
    assert row["method"] == "reg-fpn"
    assert row["metric_name"] == "RMSE"
    assert row["metric_value"] > 0.0
    assert row["ci_lower"] <= row["metric_value"] <= row["ci_upper"]
    assert row["selection_metric"] == "val_rmse"
    assert row["decoder"] == "fpn"
    assert row["adaptation"] == "frozen"
    assert pd.isna(row["class_weights"])
    assert pd.isna(row["best_val_miou"])
    assert row["best_val_epoch"] in (1, 2)

    lines = [json.loads(line) for line in curves.read_text().splitlines()]
    assert [line["event"] for line in lines] == ["epoch", "epoch", "selected"]
    assert all(line["method"] == "reg-fpn" for line in lines)
    assert all(line["val_rmse"] > 0 and line["train_rmse"] > 0 for line in lines[:2])
    assert lines[2]["best_val_rmse"] == min(line["val_rmse"] for line in lines[:2])


def test_regression_resume_skips_complete_run(tmp_path: Path) -> None:
    output = tmp_path / "out.csv"
    cfg = _config(output, {"output": {"resume": True}})
    pd.DataFrame([_resume_row(cfg, method="reg-fpn", metric_name="RMSE")]).to_csv(
        output, index=False
    )

    with (
        mock.patch("geo_eval_harness.main.get_datasets") as get_datasets,
        mock.patch("geo_eval_harness.main.build_model", return_value=_chainable_model_mock()),
    ):
        main(cfg)

    get_datasets.assert_not_called()
