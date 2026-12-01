"""Dense regression in temporal runs: RMSE views, the regression head, and target storage."""

import math

import pytest
import torch

from geo_eval_harness.datasets.loading import _ResizeTransform
from geo_eval_harness.temporal.head_training import (
    EmbeddingSample,
    HeadRecipe,
    RegressionHead,
    TemporalHead,
    train_head,
)
from geo_eval_harness.temporal.metrics import (
    bootstrap_rmse,
    per_sample_rmse,
    pooled_rmse,
    sample_rmses,
    squared_errors,
)
from geo_eval_harness.temporal.registry import AGGREGATORS, COMPOSITORS, DECODERS
from geo_eval_harness.temporal.runner import CompositedSeries, decode_target
from geo_eval_harness.temporal.series import TemporalSeries


def test_per_chip_rmse_weighs_chips_equally_unlike_pooled_rmse() -> None:
    nan = float("nan")
    target = torch.tensor([[[1.0, 1.0], [1.0, 1.0]], [[4.0, nan], [nan, nan]]])
    pred = torch.tensor([[[0.0, 2.0], [0.0, 2.0]], [[1.0, 7.0], [7.0, 7.0]]])
    sse, pixels = squared_errors(pred, target)
    assert sse.tolist() == [4.0, 9.0]
    assert pixels.tolist() == [4, 1]
    assert sample_rmses(sse, pixels).tolist() == [1.0, 3.0]
    assert per_sample_rmse(sse, pixels) == pytest.approx(2.0)
    assert pooled_rmse(sse, pixels) == pytest.approx(math.sqrt(13 / 5))

    empty = torch.zeros(1, dtype=torch.long)
    assert math.isnan(sample_rmses(torch.zeros(1), empty)[0])
    assert math.isnan(pooled_rmse(torch.zeros(1), empty))
    lower, upper = bootstrap_rmse(sse, pixels, pooled=False, n_boot=200, seed=0)
    assert 1.0 <= lower <= 2.0 <= upper <= 3.0


def _samples(generator: torch.Generator, count: int) -> list[EmbeddingSample]:
    """Return samples whose target is an affine map of the first feature channel's mean."""
    samples = []
    for index in range(count):
        features = torch.rand(2, 3, 8, 8, generator=generator)
        target = 120.0 + 80.0 * features[:, 0].mean(dim=0)
        if index % 2:
            target[:2] = float("nan")
        samples.append(
            EmbeddingSample(
                features, torch.tensor([30, 200]), torch.ones(2, dtype=torch.bool), target
            )
        )
    return samples


def _build() -> TemporalHead:
    aggregator = AGGREGATORS.build("mean", channels=3, steps=2, positional_encoding="none")
    decoder = DECODERS.build(
        "linear", in_channels=aggregator.out_channels, num_outputs=1, widths=(8,)
    )
    return TemporalHead(aggregator, decoder)


def _recipe(**overrides: object) -> HeadRecipe:
    settings = {
        "learning_rate": 0.1,
        "weight_decay": 0.0,
        "epochs": 100,
        "batch_size": 4,
        "scheduler": "none",
        "ignore_index": 255,
        "task": "regression",
    }
    return HeadRecipe(**(settings | overrides))  # type: ignore[arg-type]


def test_regression_head_overfits_a_tiny_target_ignoring_nodata() -> None:
    samples = _samples(torch.Generator().manual_seed(0), 8)
    result = train_head(
        _build, samples, samples, recipe=_recipe(), seed=0, device=torch.device("cpu")
    )
    assert isinstance(result.head, RegressionHead)
    assert result.val_miou == []
    assert len(result.val_rmse) == 100
    assert result.best_epoch == 1 + min(range(100), key=result.val_rmse.__getitem__)
    # Standardized targets let the decoder reach the 120 Mg/ha offset; the spread is about 13.
    assert result.val_rmse[0] > 1.0
    assert result.val_rmse[result.best_epoch - 1] < 0.1
    assert all(math.isfinite(loss) for loss in result.train_loss)


def test_regression_needs_float_targets() -> None:
    samples = _samples(torch.Generator().manual_seed(0), 2)
    labels = [
        EmbeddingSample(s.features, s.doy, s.frame_valid, torch.zeros(8, 8, dtype=torch.long))
        for s in samples
    ]
    with pytest.raises(ValueError, match="regression needs float targets"):
        train_head(
            _build, labels, labels, recipe=_recipe(epochs=1), seed=0, device=torch.device("cpu")
        )
    with pytest.raises(ValueError, match="segmentation needs long label maps"):
        train_head(
            _build,
            samples,
            samples,
            recipe=_recipe(epochs=1, task="segmentation"),
            seed=0,
            device=torch.device("cpu"),
        )


def test_composited_series_resizes_float_targets_and_stores_them_losslessly() -> None:
    target = torch.arange(16.0).reshape(4, 4) + 0.1
    target[1, 1] = float("nan")
    raw = TemporalSeries(
        frames=torch.rand(1, 2, 4, 4),
        doy=torch.tensor([100]),
        year=torch.tensor([0]),
        frame_valid=torch.ones(1, dtype=torch.bool),
        mask=target,
    )
    kept = CompositedSeries([raw], COMPOSITORS.build("every_acquisition"), None)[0]
    assert kept.mask.dtype == torch.long
    torch.testing.assert_close(decode_target(kept.mask), target, equal_nan=True)

    resized = CompositedSeries(
        [raw], COMPOSITORS.build("every_acquisition"), _ResizeTransform(2, "bilinear")
    )[0]
    assert resized.frames.shape == (1, 2, 2, 2)
    expected = torch.tensor([[float("nan"), 7.1], [13.1, 15.1]])
    torch.testing.assert_close(decode_target(resized.mask), expected, equal_nan=True)
