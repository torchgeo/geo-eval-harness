"""Train a temporal aggregator and an embedding decoder on stored embeddings.

The head is trained with AdamW and cross-entropy, validated every epoch with the pooled mIoU of
the whole validation split, and restored to its best validation epoch. One seed drives the head
initialization, dropout, batch order, and augmentation without changing the caller's global RNG
state.
"""

import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Literal, cast, override

import torch
from torch import nn

from geo_eval_harness.config.schema import SegmentationConfig
from geo_eval_harness.temporal.metrics import confusion_matrix, pooled_miou
from geo_eval_harness.temporal.registry import EmbeddingDecoder, TemporalAggregator

#: Learning rate the cosine schedule anneals to.
_MIN_LR = 1e-6


@dataclass(frozen=True)
class EmbeddingSample:
    """One sample's stored embeddings and label map.

    Attributes:
        features: ``(T, C, h, w)`` per-frame embeddings, or ``(C, h, w)`` for an embedding that is
            already aggregated (a backbone that reads the series natively).
        doy: ``(T,)`` long day of year per frame, or ``None`` for aggregated features.
        frame_valid: ``(T,)`` bool frame validity, or ``None`` for aggregated features.
        mask: ``(H, W)`` long label map.
    """

    features: torch.Tensor
    doy: torch.Tensor | None
    frame_valid: torch.Tensor | None
    mask: torch.Tensor

    def __post_init__(self) -> None:
        """Reject tensors whose shapes or dtypes disagree with the contract."""
        if self.mask.ndim != 2 or self.mask.dtype != torch.long:
            raise ValueError(f"mask must be a long (H, W) tensor, got {tuple(self.mask.shape)}")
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
        ignore_index: Label excluded from the loss and the confusion.
        exclude_labels: Classes left out of the validation mIoU average (e.g. a void class).
        amp: Train and validate under float16 autocast on CUDA; ignored on other devices.
        augment_dihedral: Apply one random flip and quarter rotation per training batch to the
            features and the label map alike (one of the eight dihedral transforms). Requires
            features on the label grid.
        warmup_epochs: Epochs of linear learning-rate warm-up, from ``1 / (warmup_epochs + 1)``
            of the rate up to the full rate, before ``scheduler`` takes over the remaining epochs.
        grad_clip_norm: Clip the global gradient norm to this value before each step; ``None``
            disables clipping.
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

    def __post_init__(self) -> None:
        """Reject a warm-up that leaves no epochs or a non-positive clipping norm."""
        if not 0 <= self.warmup_epochs < self.epochs:
            raise ValueError(
                f"warmup_epochs must be in [0, epochs={self.epochs}), got {self.warmup_epochs}"
            )
        if self.grad_clip_norm is not None and self.grad_clip_norm <= 0:
            raise ValueError(f"grad_clip_norm must be positive, got {self.grad_clip_norm}")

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


def _batches(
    samples: Sequence[EmbeddingSample],
    batch_size: int,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> Iterator[_Batch]:
    """Yield batches in order, or shuffled by ``generator``."""
    if generator is None:
        order = list(range(len(samples)))
    else:
        order = torch.randperm(len(samples), generator=generator).tolist()
    for start in range(0, len(order), batch_size):
        yield _collate([samples[i] for i in order[start : start + batch_size]], device)


def _dihedral(batches: Iterator[_Batch], generator: torch.Generator) -> Iterator[_Batch]:
    """Apply one of the eight dihedral transforms, drawn from ``generator``, to each batch."""
    for batch in batches:
        draw = int(torch.randint(8, (), generator=generator))
        yield batch.transformed(flip=draw >= 4, quarter_turns=draw % 4)


def _check_label_grid(samples: Sequence[EmbeddingSample]) -> None:
    """Require features on the label grid, so a spatial transform keeps them aligned."""
    for sample in samples:
        if sample.features.shape[-2:] != sample.mask.shape:
            raise ValueError(
                "augment_dihedral needs features on the label grid, got features "
                f"{tuple(sample.features.shape[-2:])} for labels {tuple(sample.mask.shape)}"
            )


def _check_samples(head: TemporalHead, samples: Sequence[EmbeddingSample], split: str) -> None:
    """Require a non-empty split whose features match the head's aggregator."""
    if not samples:
        raise ValueError(f"The {split} split is empty.")
    per_frame = {s.per_frame for s in samples}
    if per_frame != {head.aggregator is not None}:
        raise ValueError(
            f"The {split} split must hold only "
            + ("per-frame (T, C, h, w)" if head.aggregator is not None else "aggregated (C, h, w)")
            + " features for this head."
        )


@torch.no_grad()
def sample_confusions(
    head: TemporalHead,
    samples: Sequence[EmbeddingSample],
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


@dataclass(frozen=True)
class HeadTrainingResult:
    """A trained head restored to its best validation epoch, with per-epoch curves.

    Attributes:
        head: The head holding the best epoch's weights, in eval mode.
        best_epoch: The epoch (starting from one) with the highest validation mIoU; ties keep the
            earliest.
        train_loss: Sample-weighted mean training loss of each epoch.
        val_miou: Pooled validation mIoU after each epoch.
    """

    head: TemporalHead
    best_epoch: int
    train_loss: list[float]
    val_miou: list[float]


def _seed_global(seed: int, device: torch.device) -> None:
    """Seed the CPU generator and, on CUDA, the generator of ``device`` only."""
    torch.default_generator.manual_seed(seed)
    if device.type == "cuda":
        with torch.cuda.device(device):
            torch.cuda.manual_seed(seed)


def _scheduler(
    optimizer: torch.optim.Optimizer, recipe: HeadRecipe
) -> torch.optim.lr_scheduler.LRScheduler | None:
    """Return the per-epoch learning-rate schedule of ``recipe``, or ``None`` for a constant rate.

    After ``warmup_epochs`` linear warm-up epochs, ``cosine`` anneals to :data:`_MIN_LR` over the
    remaining epochs.
    """
    warmup = recipe.warmup_epochs
    if not warmup:
        if recipe.scheduler == "none":
            return None
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=recipe.epochs, eta_min=_MIN_LR
        )
    floor = _MIN_LR / recipe.learning_rate
    decay = recipe.epochs - warmup

    def factor(epoch: int) -> float:
        if epoch < warmup:
            return (epoch + 1) / (warmup + 1)
        if recipe.scheduler == "none":
            return 1.0
        return floor + (1 - floor) * (1 + math.cos(math.pi * (epoch - warmup) / decay)) / 2

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def train_head(  # noqa: PLR0913 -- the data splits, recipe, seed, and device are all independent inputs
    build_head: Callable[[], TemporalHead],
    train: Sequence[EmbeddingSample],
    val: Sequence[EmbeddingSample],
    *,
    recipe: HeadRecipe,
    seed: int,
    device: torch.device,
) -> HeadTrainingResult:
    """Train a head built by ``build_head`` and restore its best validation epoch.

    ``build_head`` is called under ``seed``, and lazily created parameters are materialized by one
    forward pass before the optimizer is built. The same seed drives dropout and, through a local
    generator, the training batch order; the global RNG state is restored afterwards.

    Args:
        build_head: Constructs the untrained head on the CPU.
        train: Training samples.
        val: Validation samples; selection uses the pooled mIoU over the whole split.
        recipe: Optimization settings.
        seed: Seed for initialization, dropout, batch order, and augmentation.
        device: Device to train on.

    Returns:
        The best-epoch head and the per-epoch training loss and validation mIoU.

    Raises:
        ValueError: If a split is empty, its features do not match the head, dihedral
            augmentation is requested for features off the label grid, or the validation split
            has no labeled pixels.
    """
    cuda_devices = [device.index or torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=cuda_devices):
        _seed_global(seed, device)
        head = build_head().to(device)
        _check_samples(head, train, "train")
        _check_samples(head, val, "validation")
        if recipe.augment_dihedral:
            _check_label_grid(train)
        head.eval()
        with torch.no_grad():
            _collate(train[:1], device).logits(head)
        return _fit(head, train, val, recipe=recipe, seed=seed, device=device)


def _fit(  # noqa: PLR0913 -- private continuation of train_head with the same inputs
    head: TemporalHead,
    train: Sequence[EmbeddingSample],
    val: Sequence[EmbeddingSample],
    *,
    recipe: HeadRecipe,
    seed: int,
    device: torch.device,
) -> HeadTrainingResult:
    """Run the epochs of :func:`train_head` on a materialized head."""
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=recipe.learning_rate, weight_decay=recipe.weight_decay
    )
    scheduler = _scheduler(optimizer, recipe)
    use_amp = recipe.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    criterion = nn.CrossEntropyLoss(ignore_index=recipe.ignore_index)
    order = torch.Generator().manual_seed(seed)
    augmentation = torch.Generator().manual_seed(seed)
    train_loss: list[float] = []
    val_miou: list[float] = []
    best_state: dict[str, torch.Tensor] = {}
    best_epoch = 0
    for epoch in range(1, recipe.epochs + 1):
        head.train()
        loss_sum = torch.zeros((), device=device)
        batches = _batches(train, recipe.batch_size, device, order)
        if recipe.augment_dihedral:
            batches = _dihedral(batches, augmentation)
        for batch in batches:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                loss = criterion(batch.logits(head).float(), batch.mask)
            scaler.scale(loss).backward()
            if recipe.grad_clip_norm is not None:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(head.parameters(), recipe.grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.detach() * len(batch.mask)
        if scheduler is not None:
            scheduler.step()
        train_loss.append(float(loss_sum) / len(train))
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
        val_miou.append(miou)
        if not best_state or miou > val_miou[best_epoch - 1]:
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_state)
    head.eval()
    return HeadTrainingResult(head, best_epoch, train_loss, val_miou)
