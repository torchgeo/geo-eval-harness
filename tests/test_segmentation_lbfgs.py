import pytest
import torch
import torch.nn.functional as F
from torch import nn

from geo_eval_harness.config.schema import SegmentationLBFGSConfig
from geo_eval_harness.models.segmentation_heads import AffineHead
from geo_eval_harness.segmentation_lbfgs import fit_affine, sample_features
from geo_eval_harness.segmentation_task import SegmentationMetrics, select_lbfgs_head


@pytest.mark.parametrize("fractions", [(1.0, 1.0), (0.73, 0.81)])
def test_sparse_features_and_dense_predictions_share_pixel_centers(
    fractions: tuple[float, float],
) -> None:
    rng = torch.Generator().manual_seed(7)
    maps = [torch.randn(2, 3, 2, 3, generator=rng), torch.randn(2, 2, 4, 1, generator=rng)]
    height, width = size = (7, 9)
    mask = torch.arange(2 * height * width).reshape(2, height, width)
    mask[0, 0, 1] = -1
    inputs = [(maps, mask, fractions)]
    features, labels = sample_features(
        iter(inputs), SegmentationLBFGSConfig(pixels=mask.numel()), ignore_index=-1, seed=3
    )
    assert labels.sort().values.tolist() == [0, *range(2, mask.numel())]

    y = (torch.arange(height) + 0.5) * (2 * fractions[0] / height) - 1
    x = (torch.arange(width) + 0.5) * (2 * fractions[1] / width) - 1
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    grid = torch.stack((xx, yy), dim=-1)[None].expand(2, -1, -1, -1)
    aligned = torch.cat(
        [
            F.grid_sample(feature_map, grid, padding_mode="border", align_corners=False)
            for feature_map in maps
        ],
        dim=1,
    )
    torch.testing.assert_close(features, aligned.permute(0, 2, 3, 1).reshape(-1, 5)[labels])

    head = AffineHead(5, 3)
    nn.init.constant_(head.bias, 1.5)
    logits = head.predict_maps(maps, size, fractions)
    torch.testing.assert_close(logits, head(aligned.permute(0, 2, 3, 1)).permute(0, 3, 1, 2))
    torch.testing.assert_close(logits.permute(0, 2, 3, 1).reshape(-1, 3)[labels], head(features))


@pytest.mark.parametrize(("pixels", "expected"), [(37, 37), (1_000, 512)])
def test_sample_is_bounded_and_seeded_across_batches(pixels: int, expected: int) -> None:
    grid_size = (20, 20)
    labels = torch.arange(1_200, dtype=torch.int16).reshape(3, *grid_size)
    labels[:, 0, :] = -1
    labels[1] = -1
    maps = [
        torch.arange(3, dtype=torch.bfloat16).reshape(3, 1, 1, 1).expand(-1, 256, -1, -1),
        torch.ones(3, 256, 1, 1, dtype=torch.bfloat16),
    ]
    fractions = (1.0, 1.0)
    config = SegmentationLBFGSConfig(pixels=pixels, feature_memory_mib=1)
    batches = [
        ([feature_map[i : i + 1] for feature_map in maps], labels[i : i + 1], fractions)
        for i in range(3)
    ]
    sampled, keys = sample_features(iter(batches), config, ignore_index=-1, seed=7)
    repeat = sample_features(iter(batches), config, ignore_index=-1, seed=7)
    _, different = sample_features(iter(batches), config, ignore_index=-1, seed=8)
    _, single = sample_features([(maps, labels, fractions)], config, ignore_index=-1, seed=7)

    assert sampled.shape == (expected, 512)
    assert sampled.dtype == torch.float32
    assert keys.dtype == torch.long
    assert sampled.device == keys.device == maps[0].device
    assert keys.unique().numel() == expected
    assert keys.min() >= 0
    assert keys.max() >= 800
    torch.testing.assert_close((sampled, keys), repeat, rtol=0, atol=0)
    torch.testing.assert_close(keys.sort().values, single.sort().values)
    assert not torch.equal(keys.sort().values, different.sort().values)
    torch.testing.assert_close(sampled[:, 0], (keys // 400).float())
    torch.testing.assert_close(sampled[:, -1], torch.ones(expected))


def test_sample_rejects_all_ignored_training_pixels() -> None:
    batches = [([torch.ones(1, 2, 2, 2)], torch.full((1, 4, 4), 255), (1.0, 1.0))]
    with pytest.raises(ValueError, match="No valid training pixels"):
        sample_features(batches, SegmentationLBFGSConfig(), ignore_index=255, seed=0)


@torch.no_grad()
def test_validation_selects_best_head_and_keeps_first_tie() -> None:
    heads = [AffineHead(1, 2) for _ in range(3)]
    for head, bias in zip(heads, ([0, 1], [1, 0], [1, 0]), strict=True):
        nn.init.zeros_(head.weight)
        head.bias.copy_(torch.tensor(bias))
    masks = torch.tensor([[[0, 0], [0, 255]]])
    batches = [([torch.ones(1, 1, 2, 2)], masks, (1.0, 1.0))]
    assert select_lbfgs_head(heads, iter(batches), ignore_index=255) == (1, 1.0)


def test_nonfinite_logits_cannot_score_as_class_zero() -> None:
    head = AffineHead(1, 2)
    nn.init.constant_(head.weight, torch.finfo(torch.float32).max)
    maps = [torch.full((1, 1, 2, 2), 2.0)]
    masks = torch.zeros(1, 2, 2, dtype=torch.long)
    with pytest.raises(FloatingPointError, match="logits"):
        select_lbfgs_head([head], iter([(maps, masks, (1.0, 1.0))]), ignore_index=255)
    logits = torch.full((1, 2, 2, 2), torch.nan)
    with pytest.raises(FloatingPointError, match="logits"):
        SegmentationMetrics(2, 255, "cpu").score(iter([(logits, masks)]))


def test_fit_affine_optimizes_full_class_space_with_missing_class() -> None:
    features = torch.tensor([[-2.0], [-1.0], [1.0], [3.0]], dtype=torch.bfloat16)
    labels = torch.tensor([0, 0, 2, 2])
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        head = fit_affine(features, labels, num_classes=3, l2=0.2, max_iter=40)

    logits = head(features.float())
    assert logits.shape == (4, 3)
    assert logits.dtype == torch.float32
    torch.testing.assert_close(logits.argmax(dim=1), labels)
    loss = F.cross_entropy(logits, labels) + 0.1 * head.weight.square().sum()
    gradient = torch.autograd.grad(loss, tuple(head.parameters()))
    for grad in gradient:
        torch.testing.assert_close(grad, torch.zeros_like(grad), rtol=0, atol=2e-4)


@pytest.mark.parametrize("invalid_label", [-1, 3])
def test_fit_affine_rejects_labels_outside_class_space(invalid_label: int) -> None:
    with pytest.raises(ValueError, match=r"expected \[0, 3\)"):
        fit_affine(
            torch.ones(2, 1), torch.tensor([1, invalid_label]), num_classes=3, l2=0.1, max_iter=1
        )


def test_fit_affine_rejects_nonfinite_training_result() -> None:
    features = torch.tensor([[1.0], [torch.nan]])
    with pytest.raises(FloatingPointError, match="Nonfinite L-BFGS"):
        fit_affine(features, torch.tensor([0, 1]), num_classes=2, l2=0.1, max_iter=1)
