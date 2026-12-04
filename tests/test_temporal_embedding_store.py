import json

import numpy as np
import pytest
import torch
from torch.utils.data import Dataset

from geo_eval_harness.models.interface import BenchModel
from geo_eval_harness.temporal import AGGREGATORS, DECODERS
from geo_eval_harness.temporal.embedding_store import (
    NativeEncoder,
    PerFrameEncoder,
    StoreKey,
    ensure_store,
    load_split,
    preload_split,
    store_dir,
)
from geo_eval_harness.temporal.head_training import (
    HeadRecipe,
    TemporalHead,
    _collate,
    train_head,
)
from geo_eval_harness.temporal.series import TemporalBatch, TemporalSeries
from tests.support.models import DatedBenchModel, bands

CPU = torch.device("cpu")


class SeriesList(Dataset[TemporalSeries]):
    def __init__(self, series: list[TemporalSeries]) -> None:
        self.series = series

    def __len__(self) -> int:
        return len(self.series)

    def __getitem__(self, index: int) -> TemporalSeries:
        return self.series[index]


class CountingModel(DatedBenchModel):
    """A z-scoring dated model that records how many frames each batched call encodes."""

    def __init__(self) -> None:
        BenchModel.__init__(self, bands(1), normalization="bandspec_zscore")
        self.spatial_features = torch.nn.Identity()
        self.calls: list[int] = []

    def forward_batch(
        self, images: torch.Tensor, *, doy: torch.Tensor | None = None
    ) -> torch.Tensor:
        self.calls.append(images.shape[0])
        return super().forward_batch(images, doy=doy)


class FakeSeriesEncoder:
    embed_dim = 2

    def __init__(self, *, fused: bool) -> None:
        self.fuses_time = fused
        self.calls = 0

    def encode_series(
        self,
        frames: torch.Tensor,
        *,
        doy: torch.Tensor,
        year: torch.Tensor,
        frame_valid: torch.Tensor,
        pixel_valid: torch.Tensor | None,
    ) -> torch.Tensor:
        self.calls += 1
        maps = torch.cat([frames, frames + doy[:, :, None, None, None]], dim=2)
        return maps.mean(dim=1, keepdim=True) if self.fuses_time else maps


def _series(steps: int, invalid: tuple[int, ...] = (), seed: int = 0) -> TemporalSeries:
    generator = torch.Generator().manual_seed(seed)
    frame_valid = torch.ones(steps, dtype=torch.bool)
    frame_valid[list(invalid)] = False
    frames = torch.rand(steps, 1, 4, 4, generator=generator) * 20
    frames[~frame_valid] = 0
    return TemporalSeries(
        frames=frames,
        doy=torch.arange(1, steps + 1, dtype=torch.long) * 10,
        year=torch.full((steps,), 2019, dtype=torch.long),
        frame_valid=frame_valid,
        mask=torch.randint(0, 3, (4, 4), generator=generator),
    )


def _dataset() -> SeriesList:
    return SeriesList([_series(3, (1,), 0), _series(2, (), 1), _series(3, (0, 2), 2)])


def _key(**overrides: object) -> StoreKey:
    values: dict[str, object] = {
        "model": "fake",
        "target": None,
        "kwargs": {"depth": 2},
        "normalization": "bandspec_zscore",
        "bands": ("b0",),
        "image_size": None,
        "interpolation": "bilinear",
        "partition": "default",
        "dataset": "pastis",
        "input_config": "every_acquisition",
        "steps": None,
        "cloud_mask": False,
        "encoder_mode": "per_frame",
        "cache_dtype": "float32",
        "layer": "spatial_features",
    }
    values.update(overrides)
    return StoreKey(**values)  # type: ignore[arg-type]


def _native_key() -> StoreKey:
    return _key(encoder_mode="native", layer=None)


def test_per_frame_encodes_only_valid_frames_and_stores_zeros_elsewhere(tmp_path) -> None:
    model = CountingModel()
    dataset = _dataset()

    directory = ensure_store(
        tmp_path,
        _key(),
        {"train": dataset},
        PerFrameEncoder(model, "spatial_features", device=CPU),
        batch_size=2,
    )

    assert model.calls == [4, 1]
    samples = load_split(directory, "train")
    assert len(samples) == 3
    for sample, series in zip(samples, dataset.series, strict=True):
        steps = series.steps
        assert sample.features.shape == (3, 1, 4, 4)
        expected = (series.frames - 10.0) / 2.0 + series.doy[:, None, None, None]
        valid = series.frame_valid
        torch.testing.assert_close(sample.features[:steps][valid], expected[valid])
        assert not sample.features[:steps][~valid].any()
        assert not sample.features[steps:].any()
        torch.testing.assert_close(sample.doy[:steps], series.doy)
        torch.testing.assert_close(sample.frame_valid[:steps], series.frame_valid)
        assert not sample.frame_valid[steps:].any()
        torch.testing.assert_close(sample.mask, series.mask)


def test_per_frame_batch_without_valid_frames_stores_zeros(tmp_path) -> None:
    model = CountingModel()
    dataset = SeriesList([_series(2, (0, 1)), _series(2, (0,))])

    directory = ensure_store(
        tmp_path,
        _key(),
        {"train": dataset},
        PerFrameEncoder(model, "spatial_features", device=CPU),
        batch_size=1,
    )

    samples = load_split(directory, "train")
    assert not samples[0].features.any()
    assert samples[1].features[1].any()


@pytest.mark.parametrize("fused", [False, True], ids=["per-frame", "fused"])
def test_native_encoder_output_is_served_per_frame_or_aggregated(tmp_path, *, fused: bool) -> None:
    dataset = _dataset()
    encoder = FakeSeriesEncoder(fused=fused)

    directory = ensure_store(
        tmp_path,
        _native_key(),
        {"train": dataset},
        NativeEncoder(encoder, device=CPU),
        batch_size=2,
    )

    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["time_axis"] == ("fused" if fused else "per_frame")
    sample = load_split(directory, "train")[1]
    series = dataset.series[1]
    if fused:
        assert sample.features.shape == (2, 4, 4)
        assert sample.doy is None
        assert sample.frame_valid is None
    else:
        assert sample.features.shape == (3, 2, 4, 4)
        torch.testing.assert_close(sample.features[:2, 0:1], series.frames)
        assert not sample.features[2:].any()
        assert sample.frame_valid.tolist() == [True, True, False]


def test_fused_encoder_on_single_frame_series_is_served_aggregated(tmp_path) -> None:
    dataset = SeriesList([_series(1, (0,), 0), _series(1, (), 1)])

    directory = ensure_store(
        tmp_path,
        _native_key(),
        {"train": dataset},
        NativeEncoder(FakeSeriesEncoder(fused=True), device=CPU),
        batch_size=2,
    )

    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["time_axis"] == "fused"
    sample = load_split(directory, "train")[0]
    assert sample.features.shape == (2, 4, 4)
    assert sample.doy is None
    torch.testing.assert_close(sample.features[1], torch.full((4, 4), 10.0))


def test_stored_splits_are_reused_and_missing_ones_encoded(tmp_path) -> None:
    dataset = _dataset()
    encoder = FakeSeriesEncoder(fused=False)
    native = NativeEncoder(encoder, device=CPU)

    first = ensure_store(tmp_path, _native_key(), {"train": dataset}, native, batch_size=2)
    stored = np.load(first / "train" / "features.npy")
    assert encoder.calls == 2
    second = ensure_store(
        tmp_path, _native_key(), {"train": dataset, "val": dataset}, native, batch_size=2
    )

    assert second == first
    assert encoder.calls == 4
    np.testing.assert_array_equal(np.load(first / "train" / "features.npy"), stored)
    manifest = json.loads((first / "manifest.json").read_text())
    assert sorted(manifest["splits"]) == ["train", "val"]
    assert manifest["key"]["input_config"] == "every_acquisition"
    assert manifest["splits"]["val"]["shapes"]["features"] == [3, 3, 2, 4, 4]
    assert manifest["splits"]["val"]["mask_dtype"] == "int64"


def test_interrupted_encoding_is_discarded_and_redone(tmp_path) -> None:
    dataset = _dataset()
    encoder = FakeSeriesEncoder(fused=False)

    class Interrupted(NativeEncoder):
        def __call__(self, batch: TemporalBatch) -> torch.Tensor:
            if encoder.calls:
                raise KeyboardInterrupt
            return super().__call__(batch)

    with pytest.raises(KeyboardInterrupt):
        ensure_store(
            tmp_path,
            _native_key(),
            {"train": dataset},
            Interrupted(encoder, device=CPU),
            batch_size=2,
        )
    directory = store_dir(tmp_path, _native_key())
    assert (directory / "train.partial").is_dir()
    (directory / "val").mkdir()

    ensure_store(
        tmp_path,
        _native_key(),
        {"train": dataset},
        NativeEncoder(encoder, device=CPU),
        batch_size=2,
    )

    assert sorted(path.name for path in directory.iterdir()) == ["manifest.json", "train"]
    assert len(load_split(directory, "train")) == 3


def test_key_digest_tracks_the_input_configuration() -> None:
    base = _key()

    assert base.digest() == _key().digest()
    assert base.digest() != _key(input_config="monthly").digest()
    assert base.digest() != _key(interpolation="bicubic").digest()
    assert base.digest() != _key(partition="0.1x_train").digest()
    assert base.digest() != _key(input_config="even", steps=6).digest()
    assert (
        _key(input_config="even", steps=6).digest() != _key(input_config="even", steps=12).digest()
    )
    with pytest.raises(ValueError, match="layer"):
        _key(layer=None)


def test_encoder_must_match_the_key(tmp_path) -> None:
    native = NativeEncoder(FakeSeriesEncoder(fused=False), device=CPU)

    with pytest.raises(ValueError, match="does not match"):
        ensure_store(tmp_path, _key(), {"train": _dataset()}, native, batch_size=2)


def test_load_split_is_memory_mapped_and_serves_subsets(tmp_path) -> None:
    dataset = _dataset()
    directory = ensure_store(
        tmp_path,
        _native_key(),
        {"train": dataset},
        NativeEncoder(FakeSeriesEncoder(fused=False), device=CPU),
        batch_size=2,
    )

    subset = load_split(directory, "train", indices=np.array([2, 0]))

    assert isinstance(subset.arrays["features"], np.memmap)
    assert len(subset) == 2
    assert subset.sample_ids.tolist() == [2, 0]
    torch.testing.assert_close(subset[0].mask, dataset.series[2].mask)
    head = subset[1:]
    assert len(head) == 1
    torch.testing.assert_close(head[0].mask, dataset.series[0].mask)
    with pytest.raises(IndexError):
        load_split(directory, "train", indices=[3])
    with pytest.raises(FileNotFoundError):
        load_split(directory, "test")


def test_stored_split_trains_a_head(tmp_path) -> None:
    directory = ensure_store(
        tmp_path,
        _native_key(),
        {"train": _dataset()},
        NativeEncoder(FakeSeriesEncoder(fused=False), device=CPU),
        batch_size=2,
    )
    train = load_split(directory, "train")
    recipe = HeadRecipe(
        learning_rate=1e-2,
        weight_decay=0.0,
        epochs=2,
        batch_size=2,
        scheduler="none",
        ignore_index=255,
    )

    result = train_head(
        lambda: TemporalHead(
            AGGREGATORS.build("mean", channels=2, steps=3, positional_encoding="none"),
            DECODERS.build("linear", in_channels=2, num_outputs=3, widths=[8]),
        ),
        train,
        train,
        recipe=recipe,
        seed=0,
        device=CPU,
    )

    assert len(result.val_miou) == 2


@pytest.mark.parametrize("fused", [False, True])
def test_preloaded_split_serves_the_stored_batches(tmp_path, *, fused: bool) -> None:
    directory = ensure_store(
        tmp_path,
        _native_key(),
        {"train": _dataset()},
        NativeEncoder(FakeSeriesEncoder(fused=fused), device=CPU),
        batch_size=2,
    )
    split = load_split(directory, "train", indices=np.array([2, 0]))

    preloaded = preload_split(split, CPU)

    lazy, batch = _collate([split[1], split[0]], CPU), preloaded.batch([1, 0])
    assert (lazy.doy is None) == fused
    for name in ("features", "doy", "frame_valid", "mask"):
        expected, value = getattr(lazy, name), getattr(batch, name)
        if expected is None:
            assert value is None
            continue
        assert value.dtype == expected.dtype
        assert torch.equal(value, expected)
    tensors = (preloaded.features, preloaded.doy, preloaded.frame_valid, preloaded.mask)
    assert split.nbytes == sum(t.nbytes for t in tensors if t is not None)
