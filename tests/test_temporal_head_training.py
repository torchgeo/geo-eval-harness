import math

import pytest
import torch

from geo_eval_harness.config.schema import SegmentationConfig
from geo_eval_harness.temporal import DECODERS, TemporalAggregator, head_training
from geo_eval_harness.temporal.head_training import (
    EmbeddingSample,
    HeadRecipe,
    TemporalHead,
    sample_confusions,
    train_head,
)
from geo_eval_harness.temporal.metrics import pooled_miou

CPU = torch.device("cpu")
CLASSES = 3
CHANNELS = 4


class MaskedMean(TemporalAggregator):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.out_channels = channels

    def forward(
        self, features: torch.Tensor, *, doy: torch.Tensor, frame_valid: torch.Tensor
    ) -> torch.Tensor:
        weight = frame_valid.to(features.dtype)[:, :, None, None, None]
        return (features * weight).sum(dim=1) / weight.sum(dim=1).clamp(min=1.0)


def _recipe(**overrides: object) -> HeadRecipe:
    values: dict[str, object] = {
        "learning_rate": 1e-2,
        "weight_decay": 0.0,
        "epochs": 3,
        "batch_size": 2,
        "scheduler": "none",
        "ignore_index": 255,
    }
    values.update(overrides)
    return HeadRecipe(**values)  # type: ignore[arg-type]


def _samples(count: int, seed: int, steps: int = 3) -> list[EmbeddingSample]:
    """Return series whose label is the class channel with the largest valid-frame mean."""
    generator = torch.Generator().manual_seed(seed)
    samples = []
    for index in range(count):
        length = steps - index % 2
        features = torch.randn(length, CHANNELS, 4, 4, generator=generator)
        frame_valid = torch.ones(length, dtype=torch.bool)
        frame_valid[0] = False
        features[0] = 100.0
        mean = features[frame_valid].mean(dim=0)
        coarse = mean[:CLASSES].argmax(dim=0)
        mask = coarse.repeat_interleave(2, dim=0).repeat_interleave(2, dim=1)
        mask[0, 0] = 255
        doy = torch.arange(1, length + 1, dtype=torch.long) * 30
        samples.append(EmbeddingSample(features, doy, frame_valid, mask))
    return samples


def _builder(decoder: str = "unet", widths: list[int] | None = None) -> TemporalHead:
    return TemporalHead(
        MaskedMean(CHANNELS),
        DECODERS.build(
            decoder, in_channels=CHANNELS, num_outputs=CLASSES, widths=widths or [8, 16]
        ),
    )


def test_recipe_reads_the_segmentation_section() -> None:
    recipe = HeadRecipe.from_segmentation(
        SegmentationConfig(learning_rate=1e-3, weight_decay=1e-4, epochs=60)
    )

    assert recipe == HeadRecipe(
        learning_rate=1e-3,
        weight_decay=1e-4,
        epochs=60,
        batch_size=64,
        scheduler="cosine",
        ignore_index=255,
        amp=True,
    )


@pytest.mark.parametrize("decoder", ["unet", "patch_linear"])
def test_head_overfits_a_small_training_set(decoder: str) -> None:
    train = _samples(4, seed=0)

    result = train_head(
        lambda: _builder(decoder),
        train,
        train,
        recipe=_recipe(epochs=60, batch_size=4, learning_rate=3e-2),
        seed=0,
        device=CPU,
    )

    confusions = sample_confusions(result.head, train, batch_size=4, ignore_index=255, device=CPU)
    assert confusions.shape[0] == len(train)
    assert pooled_miou(confusions) > 0.9
    assert result.val_miou[result.best_epoch - 1] == max(result.val_miou)
    assert result.train_loss[-1] < result.train_loss[0]


def test_best_validation_epoch_is_restored(monkeypatch: pytest.MonkeyPatch) -> None:
    scripted = iter([0.2, 0.5, 0.9, 0.4, 0.9])
    snapshots: list[dict[str, torch.Tensor]] = []
    real_confusion = head_training.sample_confusions

    def recording_confusion(head: TemporalHead, *args: object, **kwargs: object) -> torch.Tensor:
        snapshots.append({k: v.clone() for k, v in head.state_dict().items()})
        return real_confusion(head, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(head_training, "sample_confusions", recording_confusion)
    monkeypatch.setattr(head_training, "pooled_miou", lambda confusions, **_: next(scripted))

    result = train_head(
        _builder, _samples(4, 0), _samples(2, 1), recipe=_recipe(epochs=5), seed=0, device=CPU
    )

    assert result.val_miou == [0.2, 0.5, 0.9, 0.4, 0.9]
    assert result.best_epoch == 3
    assert not result.head.training
    for name, value in result.head.state_dict().items():
        torch.testing.assert_close(value, snapshots[2][name])
    assert any(not torch.equal(value, snapshots[4][k]) for k, value in snapshots[2].items())


def test_seed_determines_initialization_order_and_curves() -> None:
    train, val = _samples(5, 0), _samples(2, 1)
    initial: list[torch.Tensor] = []

    def build() -> TemporalHead:
        head = _builder()
        initial.append(head.decoder.classifier.weight.detach().clone())
        return head

    before = torch.get_rng_state()
    first = train_head(build, train, val, recipe=_recipe(), seed=3, device=CPU)
    again = train_head(build, train, val, recipe=_recipe(), seed=3, device=CPU)
    train_head(build, train, val, recipe=_recipe(epochs=1), seed=4, device=CPU)

    assert torch.equal(torch.get_rng_state(), before)
    assert first.train_loss == again.train_loss
    assert first.val_miou == again.val_miou
    for name, value in first.head.state_dict().items():
        assert torch.equal(value, again.head.state_dict()[name])
    assert torch.equal(initial[0], initial[1])
    assert not torch.equal(initial[0], initial[2])


def test_aggregated_features_train_without_an_aggregator() -> None:
    samples = [
        EmbeddingSample(s.features[s.frame_valid].mean(dim=0), None, None, s.mask)
        for s in _samples(4, 0)
    ]

    def build() -> TemporalHead:
        return TemporalHead(
            None, DECODERS.build("linear", in_channels=CHANNELS, num_outputs=CLASSES, widths=[1])
        )

    result = train_head(build, samples, samples, recipe=_recipe(epochs=2), seed=0, device=CPU)

    assert len(result.val_miou) == 2


def test_features_must_match_the_head() -> None:
    aggregated = [
        EmbeddingSample(
            torch.zeros(CHANNELS, 4, 4), None, None, torch.zeros(8, 8, dtype=torch.long)
        )
    ]

    with pytest.raises(ValueError, match="per-frame"):
        train_head(_builder, aggregated, aggregated, recipe=_recipe(), seed=0, device=CPU)


def test_sample_rejects_frame_metadata_of_the_wrong_length() -> None:
    with pytest.raises(ValueError, match="doy"):
        EmbeddingSample(
            torch.zeros(3, CHANNELS, 4, 4),
            torch.zeros(2, dtype=torch.long),
            torch.ones(3, dtype=torch.bool),
            torch.zeros(8, 8, dtype=torch.long),
        )


def test_validation_miou_leaves_out_excluded_labels(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[int, ...]] = []

    def recording_miou(confusions: torch.Tensor, *, exclude_labels: tuple[int, ...]) -> float:
        seen.append(exclude_labels)
        return pooled_miou(confusions, exclude_labels=exclude_labels)

    monkeypatch.setattr(head_training, "pooled_miou", recording_miou)
    train_head(
        _builder,
        _samples(2, 0),
        _samples(2, 1),
        recipe=_recipe(epochs=2, exclude_labels=(1,)),
        seed=0,
        device=CPU,
    )
    assert seen == [(1,), (1,)]


def _pattern_batch(height: int = 2, width: int = 3) -> head_training._Batch:
    mask = torch.arange(height * width).view(1, height, width)
    features = mask[:, None, None].float().expand(1, 2, CHANNELS, height, width)
    return head_training._Batch(
        features, torch.ones(1, 2, dtype=torch.long), torch.ones(1, 2, dtype=torch.bool), mask
    )


def test_dihedral_augmentation_keeps_features_on_the_labels_and_is_seeded() -> None:
    def draw(seed: int) -> list[head_training._Batch]:
        batches = iter([_pattern_batch() for _ in range(40)])
        return list(head_training._dihedral(batches, torch.Generator().manual_seed(seed)))

    first, again, other = draw(0), draw(0), draw(1)

    for batch in first:
        assert torch.equal(batch.features[0, 1, 2].long(), batch.mask[0])
    distinct = {tuple(batch.mask.flatten().tolist()) for batch in first}
    assert len(distinct) == 8
    assert {batch.mask.shape for batch in first} == {(1, 2, 3), (1, 3, 2)}
    assert [b.mask.tolist() for b in first] == [b.mask.tolist() for b in again]
    assert [b.mask.tolist() for b in first] != [b.mask.tolist() for b in other]


def test_dihedral_augmentation_trains_deterministically_and_needs_the_label_grid() -> None:
    train = [
        EmbeddingSample(s.features, s.doy, s.frame_valid, s.mask[::2, ::2].contiguous())
        for s in _samples(4, 0)
    ]
    recipe = _recipe(augment_dihedral=True)

    first = train_head(_builder, train, train, recipe=recipe, seed=0, device=CPU)
    again = train_head(_builder, train, train, recipe=recipe, seed=0, device=CPU)
    plain = train_head(_builder, train, train, recipe=_recipe(), seed=0, device=CPU)

    assert first.train_loss == again.train_loss
    assert first.train_loss != plain.train_loss
    with pytest.raises(ValueError, match="label grid"):
        train_head(_builder, _samples(2, 0), train, recipe=recipe, seed=0, device=CPU)


@pytest.mark.parametrize("scheduler", ["cosine", "none"])
def test_warmup_ramps_linearly_before_the_schedule(scheduler: str) -> None:
    recipe = _recipe(learning_rate=1.0, epochs=5, warmup_epochs=2, scheduler=scheduler)
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=recipe.learning_rate)
    schedule = head_training._scheduler(optimizer, recipe)
    assert schedule is not None
    rates = []
    for _ in range(recipe.epochs):
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        schedule.step()

    floor = head_training._MIN_LR
    cosine = [floor + (1 - floor) * (1 + math.cos(k * math.pi / 3)) / 2 for k in range(3)]
    decay = cosine if scheduler == "cosine" else [1.0, 1.0, 1.0]
    assert rates == pytest.approx([1 / 3, 2 / 3, *decay])


def test_recipe_rejects_a_warmup_without_training_epochs() -> None:
    with pytest.raises(ValueError, match="warmup_epochs"):
        _recipe(epochs=3, warmup_epochs=3)


def test_gradients_are_clipped_to_the_recipe_norm(monkeypatch: pytest.MonkeyPatch) -> None:
    clipped_norms: list[float] = []
    real_clip = torch.nn.utils.clip_grad_norm_

    def recording_clip(parameters: object, max_norm: float) -> torch.Tensor:
        parameters = list(parameters)  # type: ignore[call-overload]
        total = real_clip(parameters, max_norm)
        clipped_norms.append(float(torch.stack([p.grad.norm() for p in parameters]).norm()))
        assert float(total) > max_norm
        return total

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", recording_clip)
    train_head(
        _builder,
        _samples(4, 0),
        _samples(2, 1),
        recipe=_recipe(epochs=2, grad_clip_norm=1e-3),
        seed=0,
        device=CPU,
    )

    assert len(clipped_norms) == 4
    assert clipped_norms == pytest.approx([1e-3] * 4, rel=1e-3)


def _steps_taken(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Record the batch size of every optimizer step."""
    sizes: list[int] = []
    real_step = head_training._Trainer.step

    def recording_step(self: head_training._Trainer, batch: head_training._Batch) -> torch.Tensor:
        sizes.append(len(batch.mask))
        return real_step(self, batch)

    monkeypatch.setattr(head_training._Trainer, "step", recording_step)
    return sizes


@pytest.mark.parametrize(("count", "batch"), [(3, 4), (5, 2)], ids=["fewer-than-batch", "many"])
def test_step_budget_runs_exactly_its_steps_and_validates_on_cadence(
    monkeypatch: pytest.MonkeyPatch, count: int, batch: int
) -> None:
    sizes = _steps_taken(monkeypatch)
    recipe = _recipe(train_steps=7, val_every_steps=3, batch_size=batch)

    result = train_head(
        _builder, _samples(count, 0), _samples(2, 1), recipe=recipe, seed=0, device=CPU
    )

    assert sizes == [min(count, batch)] * 7
    assert result.val_steps == [3, 6, 7]
    assert len(result.train_loss) == len(result.val_miou) == 3
    assert result.best_step == result.val_steps[result.best_epoch - 1]


def test_step_batches_are_cut_from_consecutive_shuffled_passes() -> None:
    def stream(count: int, batch: int, seed: int) -> list[list[int]]:
        indices = head_training._step_indices(count, batch, torch.Generator().manual_seed(seed))
        return [next(indices) for _ in range(5)]

    flat = [index for step in stream(4, 3, 0) for index in step]
    assert sorted(flat[:4]) == sorted(flat[4:8]) == sorted(flat[8:12]) == [0, 1, 2, 3]
    assert stream(4, 3, 0) == stream(4, 3, 0) != stream(4, 3, 1)
    small = stream(3, 8, 0)
    assert all(sorted(step) == [0, 1, 2] for step in small)
    assert len({tuple(step) for step in small}) > 1


def test_best_validation_step_is_restored(monkeypatch: pytest.MonkeyPatch) -> None:
    scripted = iter([0.2, 0.9, 0.4, 0.9])
    snapshots: list[dict[str, torch.Tensor]] = []
    real_confusion = head_training.sample_confusions

    def recording_confusion(head: TemporalHead, *args: object, **kwargs: object) -> torch.Tensor:
        snapshots.append({k: v.clone() for k, v in head.state_dict().items()})
        return real_confusion(head, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(head_training, "sample_confusions", recording_confusion)
    monkeypatch.setattr(head_training, "pooled_miou", lambda confusions, **_: next(scripted))
    recipe = _recipe(train_steps=8, val_every_steps=2)

    result = train_head(_builder, _samples(4, 0), _samples(2, 1), recipe=recipe, seed=0, device=CPU)

    assert (result.best_epoch, result.best_step, result.val_steps) == (2, 4, [2, 4, 6, 8])
    for name, value in result.head.state_dict().items():
        torch.testing.assert_close(value, snapshots[1][name])


@pytest.mark.parametrize(
    "budget", [{}, {"train_steps": 5, "val_every_steps": 2}], ids=["epochs", "steps"]
)
def test_preloaded_split_trains_exactly_like_samples(budget: dict[str, int]) -> None:
    train, val = _samples(5, 0), _samples(3, 1)
    recipe = _recipe(batch_size=2, scheduler="cosine", **budget)

    def fit(*, preload: bool) -> head_training.HeadTrainingResult:
        splits = [head_training.PreloadedSplit.from_samples(s, CPU) for s in (train, val)]
        data = splits if preload else [train, val]
        return train_head(_builder, data[0], data[1], recipe=recipe, seed=2, device=CPU)

    lazy, preloaded, again = fit(preload=False), fit(preload=True), fit(preload=True)

    for other in (preloaded, again):
        assert (other.train_loss, other.val_miou) == (lazy.train_loss, lazy.val_miou)
        assert other.val_steps == lazy.val_steps
        for name, value in lazy.head.state_dict().items():
            assert torch.equal(value, other.head.state_dict()[name])
    # Series of different lengths: each batch is cut back to its own longest series.
    preloaded_train = head_training.PreloadedSplit.from_samples(train, CPU)
    batch = preloaded_train.batch([1, 3])
    assert batch.features.shape[1] == 2
    assert torch.equal(batch.features, head_training._collate([train[1], train[3]], CPU).features)


def test_step_schedule_anneals_over_steps() -> None:
    recipe = _recipe(
        learning_rate=1.0, scheduler="cosine", epochs=50, train_steps=4, val_every_steps=4
    )
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=recipe.learning_rate)
    schedule = head_training._scheduler(optimizer, recipe)
    assert schedule is not None
    rates = []
    for _ in range(recipe.train_steps or 0):
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        schedule.step()

    floor = head_training._MIN_LR
    assert rates == pytest.approx(
        [floor + (1 - floor) * (1 + math.cos(k * math.pi / 4)) / 2 for k in range(4)]
    )


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"train_steps": 5, "val_every_steps": 6}, "val_every_steps"),
        ({"train_steps": 5, "val_every_steps": 0}, "val_every_steps"),
        ({"train_steps": 5, "val_every_steps": 5, "warmup_epochs": 1}, "warmup_epochs must be 0"),
    ],
)
def test_recipe_rejects_an_unusable_step_budget(overrides: dict[str, int], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _recipe(**overrides)
