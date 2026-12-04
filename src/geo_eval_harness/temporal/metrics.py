"""Segmentation confusion matrices and their pooled and per-sample mIoU views.

Confusion matrices have true labels as rows and predictions as columns. Pooled mIoU sums the
per-sample matrices before computing IoU and is the headline metric; per-sample mIoU averages
each sample's own mIoU and serves as an audit view, since it overweights classes that are rare
but confined to a few samples.

Excluded labels (for example PASTIS void, class 19) are dropped from the targets and left out of
the class average; a prediction of an excluded label on a labeled pixel still counts as an error
for the true class. Background (class 0) is an ordinary class.
"""

from collections.abc import Collection

import torch

from geo_eval_harness.results import per_class_iou


def confusion_matrix(
    pred: torch.Tensor,
    target: torch.Tensor,
    num_classes: int,
    ignore_index: int,
    *,
    exclude_labels: Collection[int] = (),
) -> torch.Tensor:
    """Return one confusion matrix per sample.

    Args:
        pred: Predicted class ids in ``[0, num_classes)``, shape (N, H, W).
        target: Target labels, shape (N, H, W); values other than ``ignore_index`` and
            ``exclude_labels`` must lie in ``[0, num_classes)``.
        num_classes: Number of classes K.
        ignore_index: Target label of unlabeled pixels, which are dropped.
        exclude_labels: Further target labels whose pixels are dropped.

    Returns:
        Long tensor of shape (N, K, K), rows indexed by target and columns by prediction.
    """
    pred = pred.reshape(len(pred), -1)
    target = target.reshape(len(target), -1)
    valid = target != ignore_index
    for label in exclude_labels:
        valid &= target != label
    offsets = torch.arange(len(target), device=target.device).unsqueeze(1)
    indices = offsets * num_classes**2 + target * num_classes + pred
    counts = torch.bincount(indices[valid], minlength=len(target) * num_classes**2)
    return counts.reshape(len(target), num_classes, num_classes)


def _scored_ious(ious: torch.Tensor, exclude_labels: Collection[int]) -> torch.Tensor:
    """Set the IoU of excluded classes (last dimension) to NaN so means skip them."""
    if exclude_labels:
        ious = ious.clone()
        ious[..., list(exclude_labels)] = float("nan")
    return ious


def _check_confusions(confusions: torch.Tensor) -> None:
    if confusions.ndim != 3 or confusions.shape[1] != confusions.shape[2]:
        raise ValueError(f"Expected confusions of shape (N, K, K), got {tuple(confusions.shape)}")
    if confusions.shape[0] == 0:
        raise ValueError("Expected at least one confusion matrix")


def pooled_miou(confusions: torch.Tensor, *, exclude_labels: Collection[int] = ()) -> float:
    """Return mIoU of the summed confusion matrix over classes with a non-empty union.

    Args:
        confusions: Per-sample confusion matrices, shape (N, K, K).
        exclude_labels: Classes left out of the average.

    Returns:
        The pooled mIoU, or NaN when no scored class has a non-empty union.
    """
    _check_confusions(confusions)
    ious = _scored_ious(per_class_iou(confusions.sum(dim=0)), exclude_labels)
    return float(ious.nanmean())


def sample_mious(confusions: torch.Tensor, *, exclude_labels: Collection[int] = ()) -> torch.Tensor:
    """Return each sample's mIoU over its classes with a non-empty union.

    Args:
        confusions: Per-sample confusion matrices, shape (N, K, K).
        exclude_labels: Classes left out of each sample's average.

    Returns:
        Float64 tensor of shape (N,); NaN for samples without a scored non-empty class.
    """
    _check_confusions(confusions)
    confusions = confusions.to(device="cpu", dtype=torch.float64)
    intersection = confusions.diagonal(dim1=1, dim2=2)
    union = confusions.sum(dim=1) + confusions.sum(dim=2) - intersection
    ious = _scored_ious(intersection / union, exclude_labels)
    return ious.nanmean(dim=1)


def per_sample_miou(confusions: torch.Tensor, *, exclude_labels: Collection[int] = ()) -> float:
    """Return the mean of :func:`sample_mious`, skipping samples without a scored class.

    Args:
        confusions: Per-sample confusion matrices, shape (N, K, K).
        exclude_labels: Classes left out of each sample's average.

    Returns:
        The per-sample mIoU, or NaN when no sample has a scored class.
    """
    return float(sample_mious(confusions, exclude_labels=exclude_labels).nanmean())
