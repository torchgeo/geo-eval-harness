"""Fit an affine segmentation probe on a bounded sample of training pixels."""

import logging
from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from geo_eval_harness.config.schema import SegmentationLBFGSConfig

logger = logging.getLogger(__name__)

type _Batch = tuple[list[Tensor], Tensor, tuple[float, float]]


def _normalized_centers(indices: Tensor, size: int, fraction: float) -> Tensor:
    return ((indices.float() + 0.5) / size * fraction) * 2 - 1


def _neighbors(coords: Tensor, size: int) -> tuple[Tensor, Tensor, Tensor]:
    positions = ((coords + 1) * size / 2 - 0.5).clamp(0, size - 1)
    lower = positions.long()
    return lower, (lower + 1).clamp_max(size - 1), (positions - lower)[:, None]


def _sample_rows(feature_map: Tensor, images: Tensor, y: Tensor, x: Tensor) -> Tensor:
    y0, y1, wy = _neighbors(y, feature_map.shape[-2])
    x0, x1, wx = _neighbors(x, feature_map.shape[-1])
    top = feature_map[images, :, y0, x0].float().lerp_(feature_map[images, :, y0, x1].float(), wx)
    bottom = (
        feature_map[images, :, y1, x0].float().lerp_(feature_map[images, :, y1, x1].float(), wx)
    )
    return top.lerp_(bottom, wy)


def _write_features(
    features: Tensor,
    slots: Tensor,
    pixels: Tensor,
    maps: list[Tensor],
    geometry: tuple[tuple[int, int], tuple[float, float]],
) -> None:
    (height, width), (frac_h, frac_w) = geometry
    columns = features.split([feature_map.shape[1] for feature_map in maps], dim=1)
    for column, feature_map in zip(columns, maps, strict=True):
        # Limit the temporary neighbor gathers independently of the reservoir size.
        for rows, dest in zip(pixels.split(8192), slots.split(8192), strict=True):
            images = rows // (height * width)
            y = _normalized_centers(rows // width % height, height, frac_h)
            x = _normalized_centers(rows % width, width, frac_w)
            column[dest] = _sample_rows(feature_map, images, y, x)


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
        torch.empty(capacity, dtype=torch.float64, device="cpu"),
    )


@torch.no_grad()
def sample_features(
    batches: Iterable[_Batch], config: SegmentationLBFGSConfig, *, ignore_index: int, seed: int
) -> tuple[Tensor, Tensor]:
    """Keep the highest random priorities among valid pixels across the training stream.

    The feature budget applies to float32 rows, including channels from every feature map.
    """
    rng = torch.Generator().manual_seed(seed)
    sample = None
    count = 0
    for maps, masks, fractions in batches:
        flat_labels = masks.reshape(-1)
        valid = flat_labels.ne(ignore_index).nonzero(as_tuple=True)[0]
        if not valid.numel():
            continue
        if sample is None:
            sample = _allocate_sample(maps, config)
        features, labels, priorities = sample

        candidates = torch.rand(valid.numel(), generator=rng, dtype=torch.float64, device="cpu")
        keep = min(priorities.numel(), count + valid.numel())
        winners = torch.cat((priorities[:count], candidates)).topk(keep, sorted=False).indices
        existing = winners < count
        new = winners[~existing] - count
        if new.numel():
            # Keep surviving rows in place so the feature reservoir is never recopied.
            vacant = torch.ones(keep, dtype=torch.bool, device="cpu")
            vacant[winners[existing]] = False
            slots = vacant.nonzero(as_tuple=True)[0]
            priorities[slots] = candidates[new]
            pixels = valid[new.to(valid.device)]
            device = features.device
            dest = slots.to(device)
            labels[dest] = flat_labels[pixels].to(device=device, dtype=torch.long)
            _write_features(
                features,
                dest,
                pixels.to(device),
                maps,
                ((masks.shape[-2], masks.shape[-1]), fractions),
            )
        count = keep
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
) -> nn.Linear:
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
    head = nn.Linear(features.shape[1], num_classes, device=features.device, dtype=torch.float32)
    nn.init.zeros_(head.weight)
    assert head.bias is not None
    nn.init.zeros_(head.bias)
    optimizer = torch.optim.LBFGS(
        head.parameters(), lr=1.0, max_iter=max_iter, history_size=10, line_search_fn="strong_wolfe"
    )

    def closure() -> Tensor:
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(head(features), labels) + 0.5 * l2 * head.weight.square().sum()
        loss.backward()
        return loss

    with torch.autocast(device_type=features.device.type, enabled=False):
        initial_loss = optimizer.step(closure)
    finite = torch.stack(
        (initial_loss.isfinite(), head.weight.isfinite().all(), head.bias.isfinite().all())
    ).all()
    if not finite:
        raise FloatingPointError(f"Nonfinite L-BFGS loss or affine parameters for l2={l2:g}.")
    state = optimizer.state[head.weight]
    logger.info(
        "L-BFGS fit: l2=%g n_iter=%d func_evals=%d", l2, state["n_iter"], state["func_evals"]
    )
    return head.eval()


def _resize_logits(logits: Tensor, size: tuple[int, int], grid: Tensor | None) -> Tensor:
    if grid is None:
        return F.interpolate(logits, size=size, mode="bilinear", align_corners=False)
    return F.grid_sample(
        logits, grid.expand(logits.shape[0], -1, -1, -1), padding_mode="border", align_corners=False
    )


@torch.no_grad()
def predict_logits(
    head: nn.Linear, maps: list[Tensor], size: tuple[int, int], fractions: tuple[float, float]
) -> Tensor:
    """Project each native feature grid, then align and sum its class logits."""
    grid = None
    if fractions != (1.0, 1.0):
        y, x = (
            _normalized_centers(torch.arange(length, device=head.weight.device), length, fraction)
            for length, fraction in zip(size, fractions, strict=True)
        )
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        grid = torch.stack((xx, yy), dim=-1)[None]

    logits = None
    weights = head.weight.split([feature_map.shape[1] for feature_map in maps], dim=1)
    with torch.autocast(device_type=head.weight.device.type, enabled=False):
        for feature_map, weight in zip(maps, weights, strict=True):
            native = F.linear(feature_map.movedim(1, -1).float(), weight).movedim(-1, 1)
            resized = _resize_logits(native, size, grid)
            if logits is None:
                logits = resized
            else:
                logits.add_(resized)
    assert logits is not None
    assert head.bias is not None
    return logits.add_(head.bias[None, :, None, None])
