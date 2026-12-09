"""Train a temporal aggregator and an embedding decoder on stored embeddings.

A segmentation head is trained with AdamW and cross-entropy, validated every epoch with the pooled
mIoU of the whole validation split, and restored to its best validation epoch. A dense-regression
head (``HeadRecipe.task == "regression"``) predicts one channel in standardized target units,
is trained with the mean squared error over valid (finite) target pixels, and is restored to the
epoch with the lowest per-sample validation RMSE. One seed drives the head initialization,
dropout, batch order, and augmentation without changing the caller's global RNG state.

With ``HeadRecipe.train_steps`` set, the head trains for that many optimizer steps instead of
epochs, whatever the training-set size; validation then runs every ``val_every_steps`` steps and
after the last step (see :func:`train_head`).

A split is either a sequence of :class:`EmbeddingSample` items, stacked into batches as they are
drawn, or a :class:`PreloadedSplit` held on the training device and batched by index. Both give
identical batches.
"""

import itertools
import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Literal, cast, override

import torch
from torch import nn

from geo_eval_harness.config.schema import SegmentationConfig
from geo_eval_harness.temporal.metrics import (
    confusion_matrix,
    per_sample_rmse,
    pooled_miou,
    squared_errors,
)
from geo_eval_harness.temporal.registry import EmbeddingDecoder, TemporalAggregator

#: Learning rate the cosine schedule anneals to.
_MIN_LR = 1e-6


@dataclass(frozen=True)
class EmbeddingSample:
    """One sample's stored embeddings and label map or regression target.

    Attributes:
        features: ``(T, C, h, w)`` per-frame embeddings, or ``(C, h, w)`` for an embedding that is
            already aggregated (a backbone that reads the series natively).
        doy: ``(T,)`` long day of year per frame, or ``None`` for aggregated features.
        frame_valid: ``(T,)`` bool frame validity, or ``None`` for aggregated features.
        mask: ``(H, W)`` long label map, or float regression target with NaN for nodata.
    """

    features: torch.Tensor
    doy: torch.Tensor | None
    frame_valid: torch.Tensor | None
    mask: torch.Tensor

    def __post_init__(self) -> None:
        """Reject tensors whose shapes or dtypes disagree with the contract."""
        if self.mask.ndim != 2 or not (
            self.mask.dtype == torch.long or self.mask.is_floating_point()
        ):
            raise ValueError(
                f"mask must be a long or float (H, W) tensor, got {self.mask.dtype} "
                f"{tuple(self.mask.shape)}"
            )
        if self.features.ndim == 3:
            if self.doy is not None or self.frame_valid is not None:
                raise ValueError("aggregated (C, h, w) features take no doy or frame_valid")
            return
        if self.features.ndim != 4:
            raise ValueError(
                f"features must be (T, C, h, w) or (C, h, w), got {tuple(self.features.shape)}"
            )
        steps = self.features.shape[0]
        if self.doy is None or self.doy.shape != (steps,) or self.doy.dtype != torch.long:
            raise ValueError(f"per-frame features need a long ({steps},) doy")
        if (
            self.frame_valid is None
            or self.frame_valid.shape != (steps,)
            or self.frame_valid.dtype != torch.bool
        ):
            raise ValueError(f"per-frame features need a bool ({steps},) frame_valid")

    @property
    def per_frame(self) -> bool:
        """Return whether the features still carry a time axis."""
        return self.features.ndim == 4


@dataclass(frozen=True, kw_only=True)
class HeadRecipe:
    """Optimization settings for head training.

    Attributes:
        learning_rate: AdamW learning rate.
        weight_decay: AdamW weight decay.
        epochs: Training epochs; validation runs after each one.
        batch_size: Samples per optimizer step and per validation batch.
        scheduler: ``"cosine"`` anneals the learning rate per epoch to 1e-6; ``"none"`` keeps it.
        ignore_index: Label excluded from the loss and the confusion; unused by regression.
        exclude_labels: Classes left out of the validation mIoU average (e.g. a void class).
        amp: Train and validate under float16 autocast on CUDA; ignored on other devices.
        augment_dihedral: Apply one random flip and quarter rotation per training batch to the
            features and the label map alike (one of the eight dihedral transforms). Requires
            features on the label grid.
        warmup_epochs: Epochs of linear learning-rate warm-up, from ``1 / (warmup_epochs + 1)``
            of the rate up to the full rate, before ``scheduler`` takes over the remaining epochs.
        grad_clip_norm: Clip the global gradient norm to this value before each step; ``None``
            disables clipping.
        task: ``"segmentation"`` trains class logits on long label maps; ``"regression"`` trains
            one output channel on float targets.
        train_steps: Train for this many optimizer steps instead of ``epochs`` epochs; ``None``
            keeps the epoch budget. The learning-rate schedule then runs over steps and
            ``warmup_epochs`` must be 0.
        val_every_steps: Validate every this many steps, and after the last step, when
            ``train_steps`` is set; at most ``train_steps``.
    """

    learning_rate: float
    weight_decay: float
    epochs: int
    batch_size: int
    scheduler: Literal["cosine", "none"]
    ignore_index: int
    exclude_labels: tuple[int, ...] = ()
    amp: bool = False
    augment_dihedral: bool = False
    warmup_epochs: int = 0
    grad_clip_norm: float | None = None
    task: Literal["segmentation", "regression"] = "segmentation"
    train_steps: int | None = None
    val_every_steps: int = 100

    def __post_init__(self) -> None:
        """Reject a warm-up that leaves no epochs, a non-positive clipping norm, or a bad budget."""
        if not 0 <= self.warmup_epochs < self.epochs:
            raise ValueError(
                f"warmup_epochs must be in [0, epochs={self.epochs}), got {self.warmup_epochs}"
            )
        if self.grad_clip_norm is not None and self.grad_clip_norm <= 0:
            raise ValueError(f"grad_clip_norm must be positive, got {self.grad_clip_norm}")
        if self.train_steps is None:
            return
        if not 0 < self.val_every_steps <= self.train_steps:
            raise ValueError(
                f"val_every_steps must be in (0, train_steps={self.train_steps}], got "
                f"{self.val_every_steps}"
            )
        if self.warmup_epochs:
            raise ValueError("warmup_epochs must be 0 when train_steps sets a step budget")

    @property
    def schedule_length(self) -> int:
        """Return the scheduler steps of training: ``train_steps``, or else ``epochs``."""
        return self.epochs if self.train_steps is None else self.train_steps

    @classmethod
    def from_segmentation(cls, config: SegmentationConfig) -> "HeadRecipe":
        """Return the recipe a run's ``segmentation`` section declares.

        The section has no augmentation, warm-up, or clipping settings, so those stay off.
        """
        return cls(
            learning_rate=config.learning_rate,
            weight_decay=config.weight_decay,
            epochs=config.epochs,
            batch_size=config.batch_size,
            scheduler=config.scheduler,
            ignore_index=config.ignore_index,
            amp=config.amp == "fp16",
        )


class TemporalHead(nn.Module):
    """An optional temporal aggregator followed by an embedding decoder.

    Args:
        aggregator: Reduces ``(B, T, C, h, w)`` features to ``(B, C', h, w)``, or ``None`` when
            the features are already aggregated.
        decoder: Decodes the aggregated map to logits on the label grid.
    """

    def __init__(self, aggregator: TemporalAggregator | None, decoder: EmbeddingDecoder) -> None:
        super().__init__()
        self.aggregator = aggregator
        self.decoder = decoder

    @override
    def forward(
        self,
        features: torch.Tensor,
        *,
        doy: torch.Tensor | None,
        frame_valid: torch.Tensor | None,
        output_size: tuple[int, int],
    ) -> torch.Tensor:
        """Return ``(B, K, *output_size)`` logits."""
        if self.aggregator is not None:
            if doy is None or frame_valid is None:
                raise ValueError("an aggregator needs doy and frame_valid")
            features = self.aggregator(features, doy=doy, frame_valid=frame_valid)
        return self.decoder(features, output_size)


class RegressionHead(TemporalHead):
    """A temporal head whose single output is mapped from standardized to target units.

    The decoder predicts ``(target - shift) / scale``, so its output stays near unit scale
    whatever the target's units; :meth:`forward` returns predictions in target units.

    Args:
        head: The built head; its aggregator and decoder are reused.
        shift: Training-target mean.
        scale: Training-target standard deviation; must be positive.
    """

    shift: torch.Tensor
    scale: torch.Tensor

    def __init__(self, head: TemporalHead, *, shift: float, scale: float) -> None:
        super().__init__(head.aggregator, head.decoder)
        if not scale > 0:
            raise ValueError(f"scale must be positive, got {scale}")
        self.register_buffer("shift", torch.tensor(shift, dtype=torch.float32))
        self.register_buffer("scale", torch.tensor(scale, dtype=torch.float32))

    @override
    def forward(
        self,
        features: torch.Tensor,
        *,
        doy: torch.Tensor | None,
        frame_valid: torch.Tensor | None,
        output_size: tuple[int, int],
    ) -> torch.Tensor:
        """Return ``(B, 1, *output_size)`` predictions in target units."""
        out = super().forward(features, doy=doy, frame_valid=frame_valid, output_size=output_size)
        if out.shape[1] != 1:
            raise ValueError(f"a regression decoder must output one channel, got {out.shape[1]}")
        return out * self.scale + self.shift


def target_statistics(samples: "Split") -> tuple[float, float]:
    """Return the mean and standard deviation of the finite target pixels of ``samples``.

    Sums run on the CPU one sample at a time, so a preloaded split gives the same statistics.

    Raises:
        ValueError: If no target pixel is finite.
    """
    total = torch.zeros((), dtype=torch.float64)
    total_sq = torch.zeros((), dtype=torch.float64)
    count = 0
    masks = samples.mask.cpu() if isinstance(samples, PreloadedSplit) else (s.mask for s in samples)
    for mask in masks:
        target = mask.double()
        valid = target[torch.isfinite(target)]
        total += valid.sum()
        total_sq += (valid**2).sum()
        count += valid.numel()
    if not count:
        raise ValueError("The training split has no valid target pixels.")
    mean = float(total) / count
    variance = max(float(total_sq) / count - mean**2, 0.0)
    return mean, math.sqrt(variance) or 1.0


@dataclass(frozen=True)
class _Batch:
    features: torch.Tensor
    doy: torch.Tensor | None
    frame_valid: torch.Tensor | None
    mask: torch.Tensor

    def logits(self, head: TemporalHead) -> torch.Tensor:
        return head(
            self.features,
            doy=self.doy,
            frame_valid=self.frame_valid,
            output_size=(self.mask.shape[-2], self.mask.shape[-1]),
        )

    def transformed(self, *, flip: bool, quarter_turns: int) -> "_Batch":
        """Return the batch with features and mask flipped along width, then rotated."""

        def apply(value: torch.Tensor) -> torch.Tensor:
            if flip:
                value = value.flip(-1)
            return value.rot90(quarter_turns, dims=(-2, -1))

        return _Batch(apply(self.features), self.doy, self.frame_valid, apply(self.mask))


def _pad_steps(value: torch.Tensor, steps: int) -> torch.Tensor:
    """Append zero (invalid) entries along dim 0 up to ``steps``."""
    missing = steps - value.shape[0]
    if not missing:
        return value
    return torch.cat([value, value.new_zeros((missing, *value.shape[1:]))])


def _collate(samples: Sequence[EmbeddingSample], device: torch.device) -> _Batch:
    """Stack samples as float32 on ``device``, end-padding series with invalid frames."""
    mask = torch.stack([s.mask for s in samples]).to(device)
    if not samples[0].per_frame:
        features = torch.stack([s.features for s in samples])
        return _Batch(features.to(device, torch.float32), None, None, mask)
    steps = max(s.features.shape[0] for s in samples)
    return _Batch(
        torch.stack([_pad_steps(s.features, steps) for s in samples]).to(device, torch.float32),
        torch.stack([_pad_steps(cast(torch.Tensor, s.doy), steps) for s in samples]).to(device),
        torch.stack([_pad_steps(cast(torch.Tensor, s.frame_valid), steps) for s in samples]).to(
            device
        ),
        mask,
    )


@dataclass(frozen=True, eq=False)
class PreloadedSplit:
    """A split stacked once on the training device and batched by index.

    Features keep their stored dtype and are cast to float32 per batch. Per-frame series are
    end-padded with invalid frames to the longest series, and each batch is cut back to the
    longest series it holds, so batches equal those collated from the samples one by one.

    Attributes:
        features: ``(N, T, C, h, w)`` per-frame or ``(N, C, h, w)`` aggregated features.
        doy: ``(N, T)`` long day of year, or ``None`` for aggregated features.
        frame_valid: ``(N, T)`` bool frame validity, or ``None`` for aggregated features.
        mask: ``(N, H, W)`` label maps or float regression targets.
        lengths: ``(N,)`` long frames per series before padding, on the CPU; ``None`` for
            aggregated features.
    """

    features: torch.Tensor
    doy: torch.Tensor | None
    frame_valid: torch.Tensor | None
    mask: torch.Tensor
    lengths: torch.Tensor | None

    def __post_init__(self) -> None:
        """Reject arrays whose sample counts or time axes disagree."""
        count = self.mask.shape[0]
        if self.mask.ndim != 3 or self.features.shape[0] != count:
            raise ValueError("features and an (N, H, W) mask must hold the same samples")
        if self.features.ndim == 4:
            if self.doy is not None or self.frame_valid is not None or self.lengths is not None:
                raise ValueError("aggregated features take no doy, frame_valid, or lengths")
            return
        if self.features.ndim != 5:
            raise ValueError(f"features must be 4-D or 5-D, got {tuple(self.features.shape)}")
        steps = self.features.shape[:2]
        if self.doy is None or self.frame_valid is None or self.lengths is None:
            raise ValueError("per-frame features need doy, frame_valid, and lengths")
        if self.doy.shape != steps or self.frame_valid.shape != steps:
            raise ValueError(f"doy and frame_valid must have shape {tuple(steps)}")
        if self.lengths.shape != (count,) or self.lengths.device.type != "cpu":
            raise ValueError(f"lengths must be a CPU tensor of shape ({count},)")

    @classmethod
    def from_samples(
        cls, samples: Sequence[EmbeddingSample], device: torch.device
    ) -> "PreloadedSplit":
        """Stack ``samples`` on ``device``."""
        mask = torch.stack([s.mask for s in samples]).to(device)
        if not samples[0].per_frame:
            return cls(
                torch.stack([s.features for s in samples]).to(device), None, None, mask, None
            )
        lengths = torch.tensor([s.features.shape[0] for s in samples], dtype=torch.long)
        steps = int(lengths.max())
        return cls(
            torch.stack([_pad_steps(s.features, steps) for s in samples]).to(device),
            torch.stack([_pad_steps(cast(torch.Tensor, s.doy), steps) for s in samples]).to(device),
            torch.stack([_pad_steps(cast(torch.Tensor, s.frame_valid), steps) for s in samples]).to(
                device
            ),
            mask,
            lengths,
        )

    def __len__(self) -> int:
        return self.mask.shape[0]

    @property
    def per_frame(self) -> bool:
        """Return whether the features still carry a time axis."""
        return self.features.ndim == 5

    def batch(self, indices: Sequence[int]) -> _Batch:
        """Return the samples at ``indices`` as a float32 batch."""
        index = torch.as_tensor(indices, dtype=torch.long, device=self.mask.device)
        if self.lengths is None:
            return _Batch(self.features[index].float(), None, None, self.mask[index])
        steps = int(self.lengths[list(indices)].max())
        return _Batch(
            self.features[index, :steps].float(),
            cast(torch.Tensor, self.doy)[index, :steps],
            cast(torch.Tensor, self.frame_valid)[index, :steps],
            self.mask[index],
        )


type Split = Sequence[EmbeddingSample] | PreloadedSplit


def _gather(split: Split, indices: Sequence[int], device: torch.device) -> _Batch:
    """Return the samples of ``split`` at ``indices`` as a batch on ``device``."""
    if isinstance(split, PreloadedSplit):
        return split.batch(indices)
    return _collate([split[i] for i in indices], device)


def _batches(
    split: Split,
    batch_size: int,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> Iterator[_Batch]:
    """Yield batches in order, or shuffled by ``generator``."""
    if generator is None:
        order = list(range(len(split)))
    else:
        order = torch.randperm(len(split), generator=generator).tolist()
    for start in range(0, len(order), batch_size):
        yield _gather(split, order[start : start + batch_size], device)


def _step_indices(count: int, batch_size: int, generator: torch.Generator) -> Iterator[list[int]]:
    """Yield the sample indices of each step of a step budget, endlessly.

    Batches of ``min(batch_size, count)`` samples are cut from consecutive shuffled passes over
    the ``count`` samples, so a batch may span two passes. With no more samples than
    ``batch_size``, every batch is one whole pass in a new order.
    """
    size = min(batch_size, count)
    pending: list[int] = []
    while True:
        while len(pending) < size:
            pending += torch.randperm(count, generator=generator).tolist()
        yield pending[:size]
        pending = pending[size:]


def _dihedral(batches: Iterator[_Batch], generator: torch.Generator) -> Iterator[_Batch]:
    """Apply one of the eight dihedral transforms, drawn from ``generator``, to each batch."""
    for batch in batches:
        draw = int(torch.randint(8, (), generator=generator))
        yield batch.transformed(flip=draw >= 4, quarter_turns=draw % 4)


def _check_label_grid(samples: Split) -> None:
    """Require features on the label grid, so a spatial transform keeps them aligned."""
    pairs = (
        [(samples.features[0], samples.mask[0])]
        if isinstance(samples, PreloadedSplit)
        else [(sample.features, sample.mask) for sample in samples]
    )
    for features, mask in pairs:
        if features.shape[-2:] != mask.shape:
            raise ValueError(
                "augment_dihedral needs features on the label grid, got features "
                f"{tuple(features.shape[-2:])} for labels {tuple(mask.shape)}"
            )


def _check_samples(head: TemporalHead, samples: Split, split: str) -> None:
    """Require a non-empty split whose features match the head's aggregator."""
    if not len(samples):
        raise ValueError(f"The {split} split is empty.")
    if isinstance(samples, PreloadedSplit):
        per_frame = {samples.per_frame}
    else:
        per_frame = {s.per_frame for s in samples}
    if per_frame != {head.aggregator is not None}:
        raise ValueError(
            f"The {split} split must hold only "
            + ("per-frame (T, C, h, w)" if head.aggregator is not None else "aggregated (C, h, w)")
            + " features for this head."
        )


def _check_targets(samples: Split, task: str, split: str) -> None:
    """Require float targets for regression and long label maps for segmentation."""
    mask = samples.mask if isinstance(samples, PreloadedSplit) else samples[0].mask
    if mask.is_floating_point() != (task == "regression"):
        kind = "float targets" if task == "regression" else "long label maps"
        raise ValueError(f"{task} needs {kind}; the {split} split holds {mask.dtype}.")


@torch.no_grad()
def sample_confusions(
    head: TemporalHead,
    samples: Split,
    *,
    batch_size: int,
    ignore_index: int,
    device: torch.device,
) -> torch.Tensor:
    """Return one ``(K, K)`` confusion per sample (label rows, prediction columns).

    Pixels labeled ``ignore_index`` are excluded. The head is evaluated in eval mode and left in
    eval mode.
    """
    if not samples:
        raise ValueError("Cannot score an empty split.")
    head.eval()
    confusions: list[torch.Tensor] = []
    for batch in _batches(samples, batch_size, device):
        logits = batch.logits(head)
        confusions.append(
            confusion_matrix(logits.argmax(dim=1), batch.mask, logits.shape[1], ignore_index).cpu()
        )
    return torch.cat(confusions)


@torch.no_grad()
def sample_squared_errors(
    head: TemporalHead, samples: Split, *, batch_size: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return each sample's squared-error sum and valid-pixel count of a regression head.

    Non-finite target pixels are excluded (see
    :func:`~geo_eval_harness.temporal.metrics.squared_errors`). The head is evaluated in eval
    mode and left in eval mode.

    Returns:
        Float64 sums and int64 counts, each of shape (N,).
    """
    if not samples:
        raise ValueError("Cannot score an empty split.")
    head.eval()
    sums, counts = [], []
    for batch in _batches(samples, batch_size, device):
        sse, pixels = squared_errors(batch.logits(head)[:, 0].float(), batch.mask)
        sums.append(sse)
        counts.append(pixels)
    return torch.cat(sums), torch.cat(counts)


@dataclass(frozen=True)
class HeadTrainingResult:
    """A trained head restored to its best validation, with one curve point per validation.

    Validation runs after every epoch, or with a step budget every ``val_every_steps`` steps and
    after the last step.

    Attributes:
        head: The head holding the best validation's weights, in eval mode.
        best_epoch: The validation (starting from one) with the highest mIoU, or the lowest
            RMSE for regression; ties keep the earliest. Under an epoch budget this is the
            epoch.
        train_loss: Sample-weighted mean training loss since the previous validation; for
            regression, the mean squared error in standardized target units.
        val_miou: Pooled validation mIoU of each validation; empty for regression.
        val_rmse: Per-sample validation RMSE of each validation; empty for segmentation.
        val_steps: Optimizer steps completed at each validation under a step budget; empty
            under an epoch budget.
    """

    head: TemporalHead
    best_epoch: int
    train_loss: list[float]
    val_miou: list[float]
    val_rmse: list[float] = field(default_factory=list)
    val_steps: list[int] = field(default_factory=list)

    @property
    def best_step(self) -> int | None:
        """Return the optimizer step of the restored weights under a step budget, else ``None``."""
        return self.val_steps[self.best_epoch - 1] if self.val_steps else None


def _seed_global(seed: int, device: torch.device) -> None:
    """Seed the CPU generator and, on CUDA, the generator of ``device`` only."""
    torch.default_generator.manual_seed(seed)
    if device.type == "cuda":
        with torch.cuda.device(device):
            torch.cuda.manual_seed(seed)


def _scheduler(
    optimizer: torch.optim.Optimizer, recipe: HeadRecipe
) -> torch.optim.lr_scheduler.LRScheduler | None:
    """Return the learning-rate schedule of ``recipe``, or ``None`` for a constant rate.

    The schedule steps once per epoch, or once per optimizer step under a step budget, for
    :attr:`HeadRecipe.schedule_length` steps. After ``warmup_epochs`` linear warm-up epochs,
    ``cosine`` anneals to :data:`_MIN_LR` over the remaining epochs.
    """
    warmup = recipe.warmup_epochs
    length = recipe.schedule_length
    if not warmup:
        if recipe.scheduler == "none":
            return None
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=length, eta_min=_MIN_LR)
    floor = _MIN_LR / recipe.learning_rate
    decay = length - warmup

    def factor(epoch: int) -> float:
        if epoch < warmup:
            return (epoch + 1) / (warmup + 1)
        if recipe.scheduler == "none":
            return 1.0
        return floor + (1 - floor) * (1 + math.cos(math.pi * (epoch - warmup) / decay)) / 2

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def train_head(  # noqa: PLR0913 -- the data splits, recipe, seed, and device are all independent inputs
    build_head: Callable[[], TemporalHead],
    train: Split,
    val: Split,
    *,
    recipe: HeadRecipe,
    seed: int,
    device: torch.device,
) -> HeadTrainingResult:
    """Train a head built by ``build_head`` and restore its best validation.

    ``build_head`` is called under ``seed``, and lazily created parameters are materialized by one
    forward pass before the optimizer is built. The same seed drives dropout and, through a local
    generator, the training batch order; the global RNG state is restored afterwards.

    Under an epoch budget, each epoch is one shuffled pass over ``train`` (the last batch may be
    smaller) followed by a validation. Under a step budget (``recipe.train_steps``), batches are
    cut from an endless sequence of shuffled passes (see :func:`_step_indices`), so every step
    has ``min(batch_size, len(train))`` samples, and validation runs every
    ``recipe.val_every_steps`` steps and after the last step.

    Args:
        build_head: Constructs the untrained head on the CPU.
        train: Training samples, or a split preloaded on ``device``.
        val: Validation samples, or a split preloaded on ``device``; selection uses the pooled
            mIoU over the whole split, or the per-sample RMSE for regression.
        recipe: Optimization settings.
        seed: Seed for initialization, dropout, batch order, and augmentation.
        device: Device to train on.

    Returns:
        The best-validation head and its curves. A regression head is a
        :class:`RegressionHead` standardized with :func:`target_statistics` of ``train``.

    Raises:
        ValueError: If a split is empty, its features do not match the head, dihedral
            augmentation is requested for features off the label grid, or the validation split
            has no labeled pixels.
    """
    cuda_devices = [device.index or torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=cuda_devices):
        _seed_global(seed, device)
        head = build_head()
        _check_samples(head, train, "train")
        _check_samples(head, val, "validation")
        _check_targets(train, recipe.task, "train")
        _check_targets(val, recipe.task, "validation")
        if recipe.task == "regression":
            shift, scale = target_statistics(train)
            head = RegressionHead(head, shift=shift, scale=scale)
        head = head.to(device)
        if recipe.augment_dihedral:
            _check_label_grid(train)
        head.eval()
        with torch.no_grad():
            _gather(train, [0], device).logits(head)
        trainer = _Trainer(head, val, recipe=recipe, device=device)
        if recipe.train_steps is None:
            return trainer.fit_epochs(train, seed)
        return trainer.fit_steps(train, seed)


class _Trainer:
    """Optimizer, loss, and best-validation bookkeeping of one :func:`train_head` call."""

    def __init__(
        self, head: TemporalHead, val: Split, *, recipe: HeadRecipe, device: torch.device
    ) -> None:
        self.head = head
        self.val = val
        self.recipe = recipe
        self.device = device
        self.optimizer = torch.optim.AdamW(
            head.parameters(), lr=recipe.learning_rate, weight_decay=recipe.weight_decay
        )
        self.scheduler = _scheduler(self.optimizer, recipe)
        self.use_amp = recipe.amp and device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.criterion = (
            _StandardizedMSE(head.scale)
            if isinstance(head, RegressionHead)
            else nn.CrossEntropyLoss(ignore_index=recipe.ignore_index)
        )
        self.train_loss: list[float] = []
        self.val_miou: list[float] = []
        self.val_rmse: list[float] = []
        self.best_state: dict[str, torch.Tensor] = {}
        self.best = 0

    def step(self, batch: _Batch) -> torch.Tensor:
        """Take one optimizer step on ``batch`` and return its detached loss."""
        recipe, optimizer = self.recipe, self.optimizer
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.use_amp):
            loss = self.criterion(batch.logits(self.head).float(), batch.mask)
        self.scaler.scale(loss).backward()
        if recipe.grad_clip_norm is not None:
            self.scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(self.head.parameters(), recipe.grad_clip_norm)
        self.scaler.step(optimizer)
        self.scaler.update()
        return loss.detach()

    def validate(self, train_loss: float) -> None:
        """Record ``train_loss`` and a validation score; keep the weights if they improve."""
        self.train_loss.append(train_loss)
        if self.recipe.task == "regression":
            rmse = _validation_rmse(self.head, self.val, recipe=self.recipe, device=self.device)
            self.val_rmse.append(rmse)
            improved = not self.best_state or rmse < self.val_rmse[self.best - 1]
        else:
            miou = _validation_miou(self.head, self.val, recipe=self.recipe, device=self.device)
            self.val_miou.append(miou)
            improved = not self.best_state or miou > self.val_miou[self.best - 1]
        if improved:
            self.best = len(self.train_loss)
            self.best_state = {k: v.detach().clone() for k, v in self.head.state_dict().items()}

    def result(self, val_steps: list[int]) -> HeadTrainingResult:
        """Restore the best weights and return the curves."""
        self.head.load_state_dict(self.best_state)
        self.head.eval()
        return HeadTrainingResult(
            self.head, self.best, self.train_loss, self.val_miou, self.val_rmse, val_steps
        )

    def fit_epochs(self, train: Split, seed: int) -> HeadTrainingResult:
        """Train for ``recipe.epochs`` epochs, validating after each one."""
        order = torch.Generator().manual_seed(seed)
        augmentation = torch.Generator().manual_seed(seed)
        for _ in range(self.recipe.epochs):
            self.head.train()
            loss_sum = torch.zeros((), device=self.device)
            batches = _batches(train, self.recipe.batch_size, self.device, order)
            if self.recipe.augment_dihedral:
                batches = _dihedral(batches, augmentation)
            for batch in batches:
                loss_sum += self.step(batch) * len(batch.mask)
            if self.scheduler is not None:
                self.scheduler.step()
            self.validate(float(loss_sum) / len(train))
        return self.result([])

    def fit_steps(self, train: Split, seed: int) -> HeadTrainingResult:
        """Train for ``recipe.train_steps`` steps, validating every ``val_every_steps`` steps."""
        recipe = self.recipe
        assert recipe.train_steps is not None
        order = torch.Generator().manual_seed(seed)
        augmentation = torch.Generator().manual_seed(seed)
        stream = _step_indices(len(train), recipe.batch_size, order)
        batches = (_gather(train, indices, self.device) for indices in stream)
        if recipe.augment_dihedral:
            batches = _dihedral(batches, augmentation)
        val_steps: list[int] = []
        loss_sum, seen = torch.zeros((), device=self.device), 0
        self.head.train()
        for step, batch in enumerate(itertools.islice(batches, recipe.train_steps), start=1):
            loss_sum += self.step(batch) * len(batch.mask)
            seen += len(batch.mask)
            if self.scheduler is not None:
                self.scheduler.step()
            if step % recipe.val_every_steps and step != recipe.train_steps:
                continue
            self.validate(float(loss_sum) / seen)
            val_steps.append(step)
            loss_sum, seen = torch.zeros((), device=self.device), 0
            self.head.train()
        return self.result(val_steps)


def _validation_miou(
    head: TemporalHead, val: Split, *, recipe: HeadRecipe, device: torch.device
) -> float:
    """Return the pooled validation mIoU of a segmentation head."""
    use_amp = recipe.amp and device.type == "cuda"
    with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
        confusions = sample_confusions(
            head,
            val,
            batch_size=recipe.batch_size,
            ignore_index=recipe.ignore_index,
            device=device,
        )
    miou = pooled_miou(confusions, exclude_labels=recipe.exclude_labels)
    if math.isnan(miou):
        raise ValueError("The validation split has no labeled pixels.")
    return miou


def _validation_rmse(
    head: TemporalHead, val: Split, *, recipe: HeadRecipe, device: torch.device
) -> float:
    """Return the per-sample validation RMSE of a regression head."""
    use_amp = recipe.amp and device.type == "cuda"
    with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
        sse, pixels = sample_squared_errors(head, val, batch_size=recipe.batch_size, device=device)
    rmse = per_sample_rmse(sse, pixels)
    if math.isnan(rmse):
        raise ValueError("The validation split has no valid target pixels.")
    return rmse


class _StandardizedMSE(nn.Module):
    """Mean squared error over finite target pixels, in standardized target units.

    Args:
        scale: The :class:`RegressionHead` scale that standardizes errors.
    """

    def __init__(self, scale: torch.Tensor) -> None:
        super().__init__()
        self.scale = scale

    @override
    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Return the loss of ``(B, 1, H, W)`` predictions for ``(B, H, W)`` targets."""
        prediction = prediction[:, 0]
        valid = torch.isfinite(target)
        # Invalid pixels take the detached prediction as target, so they add no loss or gradient.
        error = (prediction - torch.where(valid, target, prediction.detach())) / self.scale
        return (error**2).sum() / valid.sum().clamp(min=1)
