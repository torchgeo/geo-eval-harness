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
