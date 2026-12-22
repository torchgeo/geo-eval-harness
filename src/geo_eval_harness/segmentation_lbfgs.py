"""Fit an affine segmentation probe on a bounded sample of training pixels."""

import logging
from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from geo_eval_harness.config.schema import SegmentationLBFGSConfig
from geo_eval_harness.devices import float64_device
from geo_eval_harness.linear import optimize_lbfgs
from geo_eval_harness.models.segmentation_heads import AffineHead, pixel_grid

logger = logging.getLogger(__name__)

type _Batch = tuple[list[Tensor], Tensor, tuple[float, float]]


def sample_pixel_rows(
    features: Tensor,
    slots: Tensor,
    pixels: Tensor,
    maps: list[Tensor],
    grid: Tensor,
) -> None:
    """Group selected pixels by image and interpolate only their feature rows."""
    grid = grid.flatten(0, 1)
    pixels, order = pixels.sort()
    counts = torch.bincount(pixels // len(grid), minlength=len(maps[0])).tolist()
    coordinates = grid[pixels % len(grid)].split(counts)
    destinations = slots[order].split(counts)
    columns = features.split([feature.shape[1] for feature in maps], dim=1)
    for i, (points, rows) in enumerate(zip(coordinates, destinations, strict=True)):
        if not len(rows):
            continue
        for column, feature in zip(columns, maps, strict=True):
            sampled = F.grid_sample(
                feature[i : i + 1].float(),
                points[None, None],
                padding_mode="border",
                align_corners=False,
            )
            column[rows] = sampled[0, :, 0].T


def _allocate_sample(
    maps: list[Tensor], config: SegmentationLBFGSConfig
) -> tuple[Tensor, Tensor, Tensor]:
    width = sum(feature_map.shape[1] for feature_map in maps)
    capacity = min(config.pixels, config.feature_memory_mib * 2**20 // (4 * width))
    if capacity < 1:
        raise ValueError("The sampled-pixel feature budget cannot fit one float32 row.")
    device = maps[0].device
    return (
        torch.empty((capacity, width), device=device, dtype=torch.float32),
        torch.empty(capacity, device=device, dtype=torch.long),
        torch.empty(capacity, dtype=torch.float64, device=float64_device(device)),
    )


def sample_slots(priorities: Tensor, count: int, candidates: Tensor) -> tuple[Tensor, Tensor, int]:
    """Pair winning new pixels with vacant rows, leaving surviving feature rows in place."""
    keep = min(priorities.numel(), count + candidates.numel())
    winners = torch.cat((priorities[:count], candidates)).topk(keep, sorted=False).indices
    existing = winners < count
    new = winners[~existing] - count
    vacant = torch.ones(keep, dtype=torch.bool, device=priorities.device)
    vacant[winners[existing]] = False
    slots = vacant.nonzero(as_tuple=True)[0]
    priorities[slots] = candidates[new]
    return slots, new, keep


@torch.no_grad()
def sample_features(
    batches: Iterable[_Batch], config: SegmentationLBFGSConfig, *, ignore_index: int, seed: int
) -> tuple[Tensor, Tensor]:
    """Keep the highest random priorities among valid pixels across the training stream.

    Draw one grid per image so CUDA draws do not depend on encoder batch boundaries.
    The feature budget applies to float32 rows, including channels from every feature map.
    """
    rng = None
    sample = None
    count = 0
    for maps, masks, fractions in batches:
        flat_labels = masks.reshape(-1)
        device = float64_device(maps[0].device)
        if rng is None:
            rng = torch.Generator(device=device).manual_seed(seed)
        draws = torch.empty(masks.shape, dtype=torch.float64, device=device)
        for image in draws:
            image.uniform_(generator=rng)
        valid = flat_labels.to(device).ne(ignore_index).nonzero(as_tuple=True)[0]
        if not valid.numel():
            continue
        if sample is None:
            sample = _allocate_sample(maps, config)
        features, labels, priorities = sample
        slots, new, count = sample_slots(priorities, count, draws.flatten()[valid])
        if new.numel():
            pixels = valid[new].to(features.device)
            dest = slots.to(features.device)
            labels[dest] = flat_labels.to(features.device)[pixels].long()
            grid = pixel_grid((masks.shape[-2], masks.shape[-1]), fractions, features.device)
            sample_pixel_rows(features, dest, pixels, maps, grid)
    if sample is None:
        raise ValueError("No valid training pixels for the affine segmentation probe.")
    features, labels, _ = sample
    if logger.isEnabledFor(logging.INFO):
        classes, counts = labels[:count].unique(return_counts=True)
        class_counts = dict(torch.stack((classes, counts), dim=1).tolist())
        logger.info(
            "L-BFGS sample: pixels=%d allocated_feature_bytes=%d class_counts=%s",
            count,
            features.nbytes,
            class_counts,
        )
    return features[:count], labels[:count]


@torch.enable_grad()
def fit_affine(
    features: Tensor, labels: Tensor, *, num_classes: int, l2: float, max_iter: int
) -> AffineHead:
    """Minimize mean cross-entropy plus half the L2 coefficient times squared weights."""
    features = features.detach().float()
    labels = labels.to(device=features.device, dtype=torch.long)
    if not labels.numel():
        raise ValueError("No training labels for the affine segmentation probe.")
    low, high = torch.stack(torch.aminmax(labels)).tolist()
    if low < 0 or high >= num_classes:
        raise ValueError(
            f"Training labels range from {low} to {high}; expected [0, {num_classes})."
        )
    head = AffineHead(features.shape[1], num_classes, device=features.device, dtype=torch.float32)
    nn.init.zeros_(head.weight)
    assert head.bias is not None
    nn.init.zeros_(head.bias)
    with torch.autocast(device_type=features.device.type, enabled=False):
        iterations = optimize_lbfgs(
            head, features, labels, nn.CrossEntropyLoss(), 0.5 * l2, max_iter=max_iter
        )
        with torch.no_grad():
            final_loss = (
                F.cross_entropy(head(features), labels) + 0.5 * l2 * head.weight.square().sum()
            )
    if not final_loss.isfinite():
        raise FloatingPointError(f"Nonfinite L-BFGS loss or affine parameters for l2={l2:g}.")
    logger.info("L-BFGS fit: l2=%g n_iter=%d loss=%g", l2, iterations, final_loss.item())
    return head.eval()
