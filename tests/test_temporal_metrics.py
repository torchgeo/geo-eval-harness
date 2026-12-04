"""Tests for segmentation confusion matrices and their mIoU views."""

import math

import pytest
import torch

from geo_eval_harness.temporal.metrics import (
    confusion_matrix,
    per_sample_miou,
    pooled_miou,
    sample_mious,
)

VOID = 3
IGNORE = 255


def test_confusion_matrix_drops_ignored_and_excluded_targets_but_keeps_background() -> None:
    target = torch.tensor([[[0, 1], [VOID, IGNORE]], [[2, 2], [0, VOID]]])
    pred = torch.tensor([[[0, 2], [1, 1]], [[2, VOID], [1, 0]]])
    confusions = confusion_matrix(pred, target, 4, IGNORE, exclude_labels=(VOID,))
    expected = torch.zeros(2, 4, 4, dtype=torch.long)
    expected[0, 0, 0] = 1
    expected[0, 1, 2] = 1
    expected[1, 2, 2] = 1
    expected[1, 2, VOID] = 1
    expected[1, 0, 1] = 1
    assert torch.equal(confusions, expected)


def test_pooled_and_per_sample_miou_differ_when_a_rare_class_is_confined_to_one_sample() -> None:
    # Class 0 fills both samples; class 1 appears only in sample 1 and is always missed.
    target = torch.tensor([[[0, 0, 0, 0]], [[0, 0, 0, 1]]])
    pred = torch.zeros_like(target)
    confusions = confusion_matrix(pred, target, 3, IGNORE)
    # Pooled: IoU(0) = 7/8, IoU(1) = 0, class 2 has an empty union and is skipped.
    assert pooled_miou(confusions) == pytest.approx((7 / 8 + 0) / 2)
    # Sample 0 scores only class 0 (IoU 1); sample 1 scores classes 0 (3/4) and 1 (0).
    assert torch.allclose(sample_mious(confusions), torch.tensor([1.0, 3 / 8], dtype=torch.float64))
    assert per_sample_miou(confusions) == pytest.approx((1 + 3 / 8) / 2)


def test_excluded_labels_leave_the_class_average_but_their_predictions_stay_errors() -> None:
    target = torch.tensor([[[0, 1, VOID, VOID]]])
    pred = torch.tensor([[[0, VOID, 1, 0]]])
    confusions = confusion_matrix(pred, target, 4, IGNORE, exclude_labels=(VOID,))
    # Void targets are dropped; the void prediction on class 1 is a miss, and void itself is
    # not averaged even though it has a non-empty union through that prediction.
    assert pooled_miou(confusions, exclude_labels=(VOID,)) == pytest.approx((1 + 0) / 2)
    assert per_sample_miou(confusions, exclude_labels=(VOID,)) == pytest.approx(0.5)


def test_samples_without_a_scored_class_are_skipped() -> None:
    target = torch.tensor([[[IGNORE, IGNORE]], [[1, 1]]])
    pred = torch.tensor([[[0, 0]], [[1, 1]]])
    confusions = confusion_matrix(pred, target, 2, IGNORE)
    assert math.isnan(sample_mious(confusions)[0])
    assert per_sample_miou(confusions) == pytest.approx(1.0)


def test_miou_rejects_non_square_confusions() -> None:
    with pytest.raises(ValueError, match="N, K, K"):
        pooled_miou(torch.zeros(2, 3, 4))
