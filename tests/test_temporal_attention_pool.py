"""Learned (L-TAE) temporal pooling: cached and uncached paths agree, and the head trains."""

import torch
from torch import nn
from torch.utils.data import DataLoader

from geo_eval_harness.models.temporal_pool import TemporalAttentionPool, days_since_reference
from geo_eval_harness.segmentation_probe import SegmentationProbe, SeriesFeatureCache
from geo_eval_harness.segmentation_task import SegmentationSolver


def _probe() -> SegmentationProbe:
    torch.manual_seed(0)
    backbone = nn.Sequential(nn.Conv2d(1, 16, 1), nn.ReLU(), nn.AvgPool2d(2))
    backbone.num_channels = 1
    return SegmentationProbe(backbone, ["1", "2"], num_classes=2, temporal_pool="ltae").eval()


def _series(n: int = 6, t: int = 5) -> list[dict[str, torch.Tensor]]:
    torch.manual_seed(1)
    samples = []
    for i in range(n):
        valid = torch.arange(t) < 2 + i % (t - 1)
        timestamps = torch.stack(
            [torch.tensor([15, (m + 10) % 12, 2018 + (m + 10) // 12]) for m in range(t)]
        )
        timestamps[~valid] = 0
        image = torch.randn(t, 1, 4, 4) * valid[:, None, None, None]
        mask = (image[valid].mean(0)[0] > 0).long()
        samples.append(
            {"image": image, "mask": mask, "time_valid": valid, "timestamps": timestamps}
        )
    return samples


def test_days_since_reference() -> None:
    ts = torch.tensor([[1, 8, 2018], [15, 0, 2019], [31, 9, 2019]])
    assert days_since_reference(ts).tolist() == [0, 136, 425]


def test_attention_pool_starts_as_masked_mean() -> None:
    x = torch.randn(2, 4, 32, 3, 3)
    valid = torch.tensor([[True, True, False, False], [True, True, True, True]])
    x = x * valid[:, :, None, None, None]
    out = TemporalAttentionPool(32)(x, valid, torch.zeros(2, 4))
    expected = x.sum(1) / valid.sum(1)[:, None, None, None]
    torch.testing.assert_close(out, expected)


def test_cached_ltae_matches_uncached_and_trains() -> None:
    probe = _probe()
    loader = DataLoader(_series(), batch_size=4)
    cache = probe.extract_segmentation_features(loader, cache_dtype=torch.float32)
    assert isinstance(cache, SeriesFeatureCache)
    batch = next(iter(DataLoader(_series(), batch_size=6)))
    with torch.no_grad():
        uncached = probe(
            batch["image"], time_valid=batch["time_valid"], timestamps=batch["timestamps"]
        )
        features, _ = next(cache.ordered_batches(6))
        cached = probe.head(features, 4, 4)
    torch.testing.assert_close(cached, uncached)

    solver = SegmentationSolver(model=probe, num_classes=2, lr=1e-2, device="cpu", amp=False)
    before = [p.detach().clone() for p in probe.head.pools.parameters()]
    solver.fit_cached(cache, cache, batch_size=3, epochs=2, verbose=False)
    after = list(probe.head.pools.parameters())
    assert any(not torch.equal(a, b) for a, b in zip(after, before, strict=True))
    metrics = solver.evaluate_cached(cache, batch_size=3)
    assert 0.0 <= metrics["mIoU"] <= 1.0
