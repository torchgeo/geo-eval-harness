"""Segmentation and dense-regression scores with their pooled and per-sample views.

Confusion matrices have true labels as rows and predictions as columns. Pooled mIoU sums the
per-sample matrices before computing IoU and is the headline metric; per-sample mIoU averages
each sample's own mIoU and serves as an audit view, since it overweights classes that are rare
but confined to a few samples.

Excluded labels (for example PASTIS void, class 19) are dropped from the targets and left out of
the class average; a prediction of an excluded label on a labeled pixel still counts as an error
for the true class. Background (class 0) is an ordinary class.

Dense regression keeps each sample's sum of squared errors and count of valid target pixels
(non-finite targets are nodata). The headline RMSE is computed per sample and averaged over
samples, so every chip weighs the same; pooled RMSE over all valid pixels is the audit view.
"""

import math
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


def squared_errors(pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return each sample's sum of squared errors and count over its valid target pixels.

    Args:
        pred: Predictions, shape (N, H, W).
        target: Targets, shape (N, H, W); non-finite values (NaN for nodata) are left out.

    Returns:
        Float64 squared-error sums and int64 valid-pixel counts, each of shape (N,), on the CPU.
    """
    if pred.shape != target.shape:
        raise ValueError(f"pred {tuple(pred.shape)} and target {tuple(target.shape)} differ")
    pred = pred.reshape(len(pred), -1).double()
    target = target.reshape(len(target), -1).double()
    valid = torch.isfinite(target)
    errors = torch.where(valid, pred - target, torch.zeros((), dtype=torch.float64)) ** 2
    return errors.sum(dim=1).cpu(), valid.sum(dim=1).cpu()


def _check_errors(sse: torch.Tensor, pixels: torch.Tensor) -> None:
    if sse.ndim != 1 or sse.shape != pixels.shape:
        raise ValueError(f"Expected (N,) sums and counts, got {tuple(sse.shape)}, {pixels.shape}")
    if sse.shape[0] == 0:
        raise ValueError("Expected at least one sample")


def sample_rmses(sse: torch.Tensor, pixels: torch.Tensor) -> torch.Tensor:
    """Return each sample's RMSE over its valid pixels.

    Args:
        sse: Per-sample sums of squared errors, shape (N,).
        pixels: Per-sample valid-pixel counts, shape (N,).

    Returns:
        Float64 tensor of shape (N,); NaN for samples without a valid pixel.
    """
    _check_errors(sse, pixels)
    sse, pixels = sse.cpu().double(), pixels.cpu().double()
    return torch.where(pixels > 0, sse / pixels, torch.full_like(sse, float("nan"))).sqrt()


def per_sample_rmse(sse: torch.Tensor, pixels: torch.Tensor) -> float:
    """Return the mean of :func:`sample_rmses` over samples with a valid pixel (the headline).

    Each chip weighs the same regardless of how many valid pixels it has.

    Returns:
        The per-sample RMSE, or NaN when no sample has a valid pixel.
    """
    return float(sample_rmses(sse, pixels).nanmean())


def pooled_rmse(sse: torch.Tensor, pixels: torch.Tensor) -> float:
    """Return the RMSE over all valid pixels of all samples.

    Returns:
        The pooled RMSE, or NaN when no sample has a valid pixel.
    """
    _check_errors(sse, pixels)
    total = int(pixels.sum())
    return math.sqrt(float(sse.double().sum()) / total) if total else float("nan")


def bootstrap_rmse(  # noqa: PLR0913 -- the error arrays and the resampling settings are independent
    sse: torch.Tensor,
    pixels: torch.Tensor,
    *,
    pooled: bool,
    n_boot: int,
    seed: int,
    ci: float = 95.0,
) -> tuple[float, float]:
    """Bootstrap interval of :func:`per_sample_rmse` or :func:`pooled_rmse` over samples.

    Samples are resampled with replacement, as :func:`~geo_eval_harness.results.bootstrap_miou`
    resamples images.

    Args:
        sse: Per-sample sums of squared errors, shape (N,).
        pixels: Per-sample valid-pixel counts, shape (N,).
        pooled: Bootstrap the pooled RMSE instead of the per-sample mean.
        n_boot: Resamples; below one returns NaN bounds.
        seed: Seed of the resampling.
        ci: Interval width in percent.

    Returns:
        The lower and upper percentile bounds.
    """
    _check_errors(sse, pixels)
    if n_boot < 1:
        return float("nan"), float("nan")
    sse, pixels = sse.cpu().double(), pixels.cpu().double()
    generator = torch.Generator().manual_seed(seed)
    draws = torch.randint(len(sse), (n_boot, len(sse)), generator=generator)
    if pooled:
        scores = (sse[draws].sum(dim=1) / pixels[draws].sum(dim=1)).sqrt()
    else:
        scores = sample_rmses(sse, pixels)[draws].nanmean(dim=1)
    lower = (100.0 - ci) / 200.0
    return float(torch.nanquantile(scores, lower)), float(torch.nanquantile(scores, 1 - lower))
