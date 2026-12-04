"""Run the time-series protocol of a run with a ``temporal`` section.

For each dataset, the runner:

1. loads the train, validation, and test acquisition series (with cloud masks if requested),
   composites them into the configured input configuration, and resizes them to
   ``input.image_size`` when set;
2. encodes every split once into the embedding store under ``temporal.embedding_dir``, either
   frame by frame with the deepest ``segmentation.layers`` entry or natively with a series
   encoder; a complete store is reused without building the model;
3. keeps the ``temporal.label_ratio`` subset of training samples drawn with ``runtime.seed`` and
   records it under ``<results dir>/label_subsets/``;
4. trains the aggregator and decoder on the stored embeddings, for ``segmentation.epochs``
   epochs or ``temporal.train_steps`` optimizer steps, and restores the best validation;
   with ``temporal.preload: auto`` the training and validation embeddings are first copied to
   the CUDA device when they fit in :data:`PRELOAD_MEMORY_FRACTION` of its free memory;
5. scores the test split with pooled mIoU (the headline) and per-sample mIoU, leaving the
   dataset's void class out of the loss and the metrics, and appends a
   :class:`~geo_eval_harness.results.TemporalResult` row with its sidecar.

Regression datasets (``task == "regression"``, one float target per pixel with NaN for nodata)
follow the same steps with a one-channel decoder trained on the masked mean squared error and
selected on the lowest validation RMSE. The test split is scored with RMSE per chip averaged
over chips (the ``RMSE`` row, the headline) and pooled over all valid pixels (the
``RMSE_pooled`` row). Both rows have method ``reg-temporal`` and share a sidecar with the
per-chip RMSEs.
"""

import dataclasses
import logging
from collections.abc import Callable, Sequence, Sized
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast, override

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from geo_eval_harness.config.presets import (
    NORMALIZATIONS,
    ModelPreset,
    build_model,
    model_constructor,
    resolve_run_config,
)
from geo_eval_harness.config.run import RunConfig
from geo_eval_harness.config.schema import TemporalConfig
from geo_eval_harness.datasets import BenchDataset, get_bench_dataset_class
from geo_eval_harness.datasets.label_subset import (
    label_subset_indices,
    read_label_subset,
    write_label_subset,
)
from geo_eval_harness.datasets.loading import _ResizeTransform
from geo_eval_harness.epoch_metrics import EpochMetricsWriter
from geo_eval_harness.models.interface import BenchModel
from geo_eval_harness.results import (
    TemporalResult,
    bootstrap_miou,
    format_setup_value,
    sanitize_name,
    segmentation_setup_columns,
    temporal_setup_columns,
    write_temporal_regression_result,
    write_temporal_result,
)
from geo_eval_harness.resume import (
    TEMPORAL_HEADLINE_METRICS,
    completed_temporal_keys,
    temporal_config_hash,
    temporal_row_key,
)
from geo_eval_harness.temporal.embedding_store import (
    BatchEncoder,
    NativeEncoder,
    PerFrameEncoder,
    StoredSplit,
    StoreKey,
    TimeAxis,
    ensure_store,
    load_split,
    preload_split,
)
from geo_eval_harness.temporal.head_training import (
    EmbeddingSample,
    HeadRecipe,
    HeadTrainingResult,
    Split,
    TemporalHead,
    _scheduler,
    sample_confusions,
    sample_squared_errors,
    train_head,
)
from geo_eval_harness.temporal.metrics import (
    bootstrap_rmse,
    per_sample_rmse,
    pooled_miou,
    pooled_rmse,
    sample_mious,
    sample_rmses,
)
from geo_eval_harness.temporal.registry import AGGREGATORS, COMPOSITORS, DECODERS, Compositor
from geo_eval_harness.temporal.series import TemporalBatch, TemporalSeries

logger = logging.getLogger(__name__)

#: ``method`` of temporal segmentation rows; the setup and temporal columns describe the protocol.
METHOD = "seg-temporal"
#: ``method`` of temporal regression rows.
REGRESSION_METHOD = "reg-temporal"
#: ``metric_name`` of the headline and the pooled rows of regression datasets.
REGRESSION_METRIC = TEMPORAL_HEADLINE_METRICS["regression"]
POOLED_REGRESSION_METRIC = f"{REGRESSION_METRIC}_pooled"
#: ``selection_metric`` cell of regression rows: the epoch with the lowest validation RMSE.
REGRESSION_SELECTION_METRIC = "val_rmse"
#: ``temporal.aggregator`` value that trains the decoder on fused (already aggregated) embeddings.
NO_AGGREGATOR = "none"
#: Fraction of a CUDA device's free memory the preloaded training and validation embeddings may
#: fill; the rest stays free for head activations and other jobs on a shared device.
PRELOAD_MEMORY_FRACTION = 0.5
_SPLITS = ("train", "val", "test")


def _validate_series_dataset(temporal: TemporalConfig, dataset: type[BenchDataset]) -> None:
    """Reject a dataset that cannot supply the series, masks, or dates a temporal run asks for."""
    if dataset.task not in ("segmentation", "regression"):
        raise ValueError(
            f"Temporal runs evaluate segmentation datasets and dense regression datasets; "
            f"{dataset.name!r} is a {dataset.task} dataset."
        )
    if not dataset.supports_series:
        raise ValueError(f"Dataset {dataset.name!r} provides no acquisition series.")
    if temporal.cloud_mask and not dataset.supports_cloud_mask:
        raise ValueError(f"Dataset {dataset.name!r} has no cloud masks; set cloud_mask: false.")
    if temporal.positional_encoding == "sinusoidal_doy" and not dataset.has_dates:
        raise ValueError(
            f"Dataset {dataset.name!r} has no acquisition dates; use positional_encoding "
            "seq_index or none."
        )


def validate_temporal_setup(
    cfg: RunConfig,
    preset: ModelPreset,
    dataset: type[BenchDataset],
    *,
    check_model: bool = True,
) -> None:
    """Reject a resolved temporal run that cannot evaluate ``dataset``, without loading data.

    Args:
        cfg: Run configuration resolved for ``dataset`` (see ``resolve_run_config``).
        preset: The resolved model preset.
        dataset: The dataset class.
        check_model: Import the model class to check that it encodes series natively. Config
            loading and dry runs pass ``False`` so optional model dependencies stay unimported.

    Raises:
        ValueError: If the dataset is not a series segmentation or regression dataset, lacks a
            requested cloud mask, the aggregator or decoder is unknown, the warm-up leaves no
            epoch, or the model cannot encode in the requested mode.
    """
    temporal = cfg.temporal
    if temporal is None:
        raise ValueError("A temporal run needs a temporal section.")
    _validate_series_dataset(temporal, dataset)
    _validate_head_names(temporal)
    if temporal.warmup_epochs >= cfg.segmentation.epochs:
        raise ValueError("temporal.warmup_epochs must be smaller than segmentation.epochs")
    if preset.kwargs.get("mode") == "empirical":
        raise ValueError(
            "Empirical RCF fits its filters to images; temporal runs do not support it."
        )
    if temporal.encoder_mode == "native":
        if check_model:
            native_time_axis(preset)
    elif not cfg.segmentation.layers:
        raise ValueError(
            f"per_frame encoding hooks the deepest segmentation layer; {preset.name!r} sets no "
            "segmentation.layers."
        )


def _validate_head_names(temporal: TemporalConfig) -> None:
    """Reject an aggregator or decoder name that the temporal registries do not hold."""
    if temporal.aggregator != NO_AGGREGATOR and temporal.aggregator not in AGGREGATORS:
        raise ValueError(
            f"Unknown temporal aggregator {temporal.aggregator!r}; choose from "
            f"{[NO_AGGREGATOR, *AGGREGATORS.names()]}"
        )
    if temporal.decoder not in DECODERS:
        raise ValueError(
            f"Unknown embedding decoder {temporal.decoder!r}; choose from {list(DECODERS.names())}"
        )


def native_time_axis(preset: ModelPreset) -> TimeAxis:
    """Return the time axis a native series encoder declares, without building it.

    Raises:
        ValueError: If the model does not encode series natively or does not declare whether it
            fuses time.
    """
    constructor = model_constructor(preset)
    is_model = isinstance(constructor, type) and issubclass(constructor, BenchModel)
    if not (is_model and constructor.supports_series):
        raise ValueError(
            f"Model {preset.name!r} does not encode series natively; use encoder_mode 'per_frame'."
        )
    fuses_time = getattr(constructor, "fuses_time", None)
    if not isinstance(fuses_time, bool):
        raise ValueError(f"Model {preset.name!r} does not declare whether it fuses time.")  # noqa: TRY004 - a CLI configuration error
    return "fused" if fuses_time else "per_frame"


class CompositedSeries(Dataset[TemporalSeries]):
    """Composite each raw series and optionally resize it with its masks.

    Frames are resized with ``interpolation``; the label map, a float regression target, and
    ``pixel_valid`` use ``nearest-exact``, as image runs resize their masks.

    Args:
        series: Raw :class:`TemporalSeries` items.
        compositor: The input configuration.
        resize: Resize transform of ``input.image_size``, or ``None`` to keep the size.
    """

    def __init__(
        self,
        series: Dataset[TemporalSeries],
        compositor: Compositor,
        resize: _ResizeTransform | None,
    ) -> None:
        self.series = series
        self.compositor = compositor
        self.resize = resize

    def __len__(self) -> int:
        return len(cast(Sized, self.series))

    @override
    def __getitem__(self, index: int) -> TemporalSeries:
        sample = self.compositor(self.series[index])
        if not sample.mask.is_floating_point():
            return self._resized(sample)
        target = sample.mask
        # A placeholder label map keeps the resize transform's long cast away from the target.
        sample = self._resized(
            dataclasses.replace(sample, mask=torch.zeros(target.shape, dtype=torch.long))
        )
        if target.shape != sample.mask.shape:
            size = (sample.mask.shape[0], sample.mask.shape[1])
            target = F.interpolate(target[None, None], size, mode="nearest-exact")[0, 0]
        return dataclasses.replace(sample, mask=target)

    def _resized(self, sample: TemporalSeries) -> TemporalSeries:
        if self.resize is None or sample.frames.shape[-2:] == (self.resize.image_size,) * 2:
            return sample
        resized = self.resize({"image": sample.frames, "mask": sample.mask})
        pixel_valid = sample.pixel_valid
        if pixel_valid is not None:
            size = (self.resize.image_size,) * 2
            pixel_valid = F.interpolate(pixel_valid[None].float(), size, mode="nearest-exact")
            pixel_valid = pixel_valid[0].bool()
        return dataclasses.replace(
            sample, frames=resized["image"], mask=resized["mask"], pixel_valid=pixel_valid
        )


def _series_splits(cfg: RunConfig, bench: BenchDataset) -> dict[str, CompositedSeries]:
    """Return the composited series of every split."""
    temporal = cfg.temporal
    assert temporal is not None
    bands = tuple(spec.name for spec in bench.resolve_band_specs(cfg.input.bands))
    image_size = cfg.input.image_size
    resize = None if image_size is None else _ResizeTransform(image_size, cfg.input.interpolation)
    compositor = COMPOSITORS.build(temporal.input_config, steps=temporal.steps)
    return {
        split: CompositedSeries(
            bench.get_series_dataset(
                split,
                bands=bands,
                partition=cfg.input.partition if split == "train" else "default",
                cloud_mask=temporal.cloud_mask,
            ),
            compositor,
            resize,
        )
        for split in _SPLITS
    }


class LazyEncoder:
    """A :class:`~geo_eval_harness.temporal.embedding_store.BatchEncoder` built on first use.

    A complete store never calls its encoder, so the model is only built (and its weights only
    loaded) when a split still needs encoding.

    Args:
        build: Returns the encoder; its mode, layer, and time axis must match the declared ones.
        mode: Encoder mode of the store key.
        layer: Hooked layer of the store key.
        time_axis: Time axis the encoder declares.
    """

    def __init__(
        self,
        build: Callable[[], BatchEncoder],
        *,
        mode: Literal["per_frame", "native"],
        layer: str | None,
        time_axis: TimeAxis,
    ) -> None:
        self._build = build
        self._encoder: BatchEncoder | None = None
        self.mode = mode
        self.layer = layer
        self.time_axis = time_axis

    def __call__(self, batch: TemporalBatch) -> torch.Tensor:
        """Encode one batch, building the encoder first if needed."""
        if self._encoder is None:
            encoder = self._build()
            if (encoder.mode, encoder.layer, encoder.time_axis) != (
                self.mode,
                self.layer,
                self.time_axis,
            ):
                raise ValueError(
                    f"The built encoder ({encoder.mode}, {encoder.layer!r}, {encoder.time_axis}) "
                    f"does not match the declared ({self.mode}, {self.layer!r}, {self.time_axis})."
                )
            self._encoder = encoder
        return self._encoder(batch)


def _build_encoder(
    cfg: RunConfig,
    preset: ModelPreset,
    bench: BenchDataset,
    splits: dict[str, CompositedSeries],
) -> BatchEncoder:
    """Build the model on ``runtime.device`` and wrap it for the configured encoder mode."""
    temporal = cfg.temporal
    assert temporal is not None
    device = torch.device(cfg.runtime.device)
    raw = splits["train"].series[0].frames
    image_size = cfg.input.image_size or raw.shape[-1]
    torch.manual_seed(cfg.runtime.seed)
    model = build_model(
        preset,
        native_image_size=image_size,
        resized_from=(raw.shape[-2], raw.shape[-1]),
        bands=bench.resolve_band_specs(cfg.input.bands),
        normalization=NORMALIZATIONS[cfg.input.normalization],
    )
    model.to(device).eval()
    if temporal.encoder_mode == "native":
        return NativeEncoder(model, device=device)
    return PerFrameEncoder(
        model, cfg.segmentation.layers[0], device=device, frame_batch_size=cfg.runtime.batch_size
    )


def encode_dataset(cfg: RunConfig, preset: ModelPreset, ds_name: str, normalization: str) -> Path:
    """Store the embeddings of every split of ``ds_name`` and return the store directory.

    Args:
        cfg: Run configuration resolved for the dataset.
        preset: The resolved model preset.
        ds_name: Dataset name.
        normalization: Normalization recorded in result rows and the store key.

    Returns:
        The store directory holding every split.
    """
    temporal = cfg.temporal
    assert temporal is not None
    bench = get_bench_dataset_class(ds_name)()
    bands = tuple(spec.name for spec in bench.resolve_band_specs(cfg.input.bands))
    per_frame = temporal.encoder_mode == "per_frame"
    layer = cfg.segmentation.layers[0] if per_frame else None
    key = StoreKey(
        model=preset.name,
        target=preset.target,
        kwargs=preset.kwargs,
        normalization=normalization,
        bands=bands,
        image_size=cfg.input.image_size,
        interpolation=cfg.input.interpolation,
        partition=cfg.input.partition,
        dataset=ds_name,
        input_config=temporal.input_config,
        steps=temporal.steps,
        cloud_mask=temporal.cloud_mask,
        encoder_mode=temporal.encoder_mode,
        cache_dtype=cfg.segmentation.cache_dtype,
        layer=layer,
    )
    splits = _series_splits(cfg, bench)
    encoder = LazyEncoder(
        lambda: _build_encoder(cfg, preset, bench, splits),
        mode=temporal.encoder_mode,
        layer=layer,
        time_axis="per_frame" if per_frame else native_time_axis(preset),
    )
    return ensure_store(
        Path(temporal.embedding_dir),
        key,
        splits,
        encoder,
        batch_size=cfg.runtime.batch_size,
        num_workers=cfg.runtime.workers,
    )


def label_subset(
    directory: Path, ds_name: str, n_train: int, ratio: float, seed: int
) -> np.ndarray:
    """Return the training subset of ``ratio`` and ``seed``, recorded once in ``directory``.

    The file ``<dataset>_r<ratio>_s<seed>.txt`` is written on first use and checked afterwards.

    Raises:
        ValueError: If a recorded subset differs, which means the training split changed.
    """
    indices = label_subset_indices(n_train, ratio, seed)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{sanitize_name(ds_name)}_r{format_setup_value(ratio)}_s{seed}.txt"
    if not path.exists():
        write_label_subset(path, indices)
    elif not np.array_equal(read_label_subset(path), indices):
        raise ValueError(f"{path} records another subset; the training split has changed.")
    return indices


def _head_factory(
    cfg: RunConfig, *, fused: bool, channels: int, steps: int, num_classes: int
) -> Callable[[], TemporalHead]:
    """Return a builder of the configured aggregator and decoder for stored embeddings.

    Raises:
        ValueError: If the aggregator setting disagrees with the stored time axis.
    """
    temporal = cfg.temporal
    assert temporal is not None
    if fused and temporal.aggregator != NO_AGGREGATOR:
        raise ValueError(
            "The encoder fuses time, so its embeddings take no temporal aggregator; set "
            f"temporal.aggregator: {NO_AGGREGATOR}."
        )
    if not fused and temporal.aggregator == NO_AGGREGATOR:
        raise ValueError(
            f"The stored embeddings keep one map per frame; temporal.aggregator "
            f"{NO_AGGREGATOR!r} needs an encoder that fuses time."
        )

    def build() -> TemporalHead:
        aggregator = None
        if not fused:
            aggregator = AGGREGATORS.build(
                temporal.aggregator,
                channels=channels,
                steps=steps,
                positional_encoding=temporal.positional_encoding,
            )
        decoder = DECODERS.build(
            temporal.decoder,
            in_channels=channels if aggregator is None else aggregator.out_channels,
            num_outputs=num_classes,
            widths=temporal.decoder_widths,
        )
        return TemporalHead(aggregator, decoder)

    return build


def head_recipe(
    cfg: RunConfig,
    dataset: type[BenchDataset],
    *,
    task: Literal["segmentation", "regression"] = "segmentation",
) -> HeadRecipe:
    """Return the head recipe of the ``segmentation`` and ``temporal`` sections.

    ``temporal.train_steps`` and ``temporal.val_every_steps`` set the recipe's step budget.

    A dataset's void class replaces ``segmentation.ignore_index`` in the loss. A void label that
    is also a class index is left out of the mIoU average; one outside the classes (such as 255)
    never appears in a confusion matrix. ``task`` is the dataset's task.
    """
    temporal = cfg.temporal
    assert temporal is not None
    void = dataset.void_class
    return dataclasses.replace(
        HeadRecipe.from_segmentation(cfg.segmentation),
        ignore_index=cfg.segmentation.ignore_index if void is None else void,
        exclude_labels=(void,) if void is not None and void < dataset.num_classes else (),
        warmup_epochs=temporal.warmup_epochs,
        grad_clip_norm=temporal.grad_clip_norm,
        augment_dihedral=temporal.augment_dihedral,
        task=task,
        train_steps=temporal.train_steps,
        val_every_steps=temporal.val_every_steps,
    )


def _task(dataset: type[BenchDataset]) -> Literal["segmentation", "regression"]:
    return "regression" if dataset.task == "regression" else "segmentation"


@dataclass(frozen=True)
class _FittedHead:
    training: HeadTrainingResult
    test: Sequence[EmbeddingSample]
    feature_dim: int
    n_train: int
    n_val: int


def _free_device_memory(device: torch.device) -> int | None:
    """Return the free bytes of a CUDA ``device``, or ``None`` for other devices."""
    if device.type != "cuda":
        return None
    return torch.cuda.mem_get_info(device)[0]


def preloaded_splits(
    splits: Sequence[StoredSplit], device: torch.device, mode: Literal["auto", "none"]
) -> list[Split]:
    """Return ``splits`` copied to ``device`` if ``mode`` is ``auto`` and they fit, else as is.

    They fit when their bytes stay within :data:`PRELOAD_MEMORY_FRACTION` of the device's free
    memory; only CUDA devices report it. Both forms give identical training batches.
    """
    if mode == "none":
        return list(splits)
    free = _free_device_memory(device)
    needed = sum(split.nbytes for split in splits)
    if free is None or needed > PRELOAD_MEMORY_FRACTION * free:
        logger.info("Reading head-training embeddings from disk per batch (%d bytes)", needed)
        return list(splits)
    logger.info("Preloading %d bytes of head-training embeddings onto %s", needed, device)
    return [preload_split(split, device) for split in splits]


def _fit_head(
    cfg: RunConfig, directory: Path, subset: np.ndarray, dataset: type[BenchDataset]
) -> _FittedHead:
    """Train the head on the stored embeddings of the training subset."""
    temporal = cfg.temporal
    assert temporal is not None
    device = torch.device(cfg.runtime.device)
    recipe = head_recipe(cfg, dataset, task=_task(dataset))
    train = load_split(directory, "train", indices=subset)
    val, test = load_split(directory, "val"), load_split(directory, "test")
    features = [split.arrays["features"] for split in (train, val, test)]
    build = _head_factory(
        cfg,
        fused=train.fused,
        channels=features[0].shape[2],
        steps=max(array.shape[1] for array in features),
        num_classes=dataset.num_classes,
    )
    train_data, val_data = preloaded_splits([train, val], device, temporal.preload)
    training = train_head(
        build, train_data, val_data, recipe=recipe, seed=cfg.runtime.seed, device=device
    )
    return _FittedHead(training, test, features[0].shape[2], len(train), len(val))


@dataclass(frozen=True)
class TemporalOutcome:
    """A trained head's test scores.

    Attributes:
        training: The trained head with its per-epoch curves.
        confusions: Per-sample test confusion matrices (N, K, K).
        miou: Pooled test mIoU, the headline.
        sample_miou: Each test sample's mIoU (N,).
        ci: Bootstrap interval of the pooled mIoU over test samples.
        feature_dim: Channels of the stored embeddings.
        n_train: Training samples after label subsampling.
        n_val: Validation samples.
        n_test: Test samples.
    """

    training: HeadTrainingResult
    confusions: torch.Tensor
    miou: float
    sample_miou: torch.Tensor
    ci: tuple[float, float]
    feature_dim: int
    n_train: int
    n_val: int
    n_test: int


def fit_and_score(
    cfg: RunConfig, directory: Path, subset: np.ndarray, dataset: type[BenchDataset]
) -> TemporalOutcome:
    """Train the head on the stored embeddings of the training subset and score the test split."""
    device = torch.device(cfg.runtime.device)
    recipe = head_recipe(cfg, dataset)
    fitted = _fit_head(cfg, directory, subset, dataset)
    training, test = fitted.training, fitted.test
    with torch.autocast(
        device.type, dtype=torch.float16, enabled=recipe.amp and device.type == "cuda"
    ):
        confusions = sample_confusions(
            training.head,
            test,
            batch_size=recipe.batch_size,
            ignore_index=recipe.ignore_index,
            device=device,
        )
    return TemporalOutcome(
        training=training,
        confusions=confusions,
        miou=pooled_miou(confusions, exclude_labels=recipe.exclude_labels),
        sample_miou=sample_mious(confusions, exclude_labels=recipe.exclude_labels),
        ci=bootstrap_miou(
            confusions,
            n_boot=cfg.classification.bootstrap_samples,
            seed=cfg.runtime.seed,
            exclude_labels=recipe.exclude_labels,
        ),
        feature_dim=fitted.feature_dim,
        n_train=fitted.n_train,
        n_val=fitted.n_val,
        n_test=len(test),
    )


@dataclass(frozen=True)
class RegressionOutcome:
    """A trained regression head's test scores.

    Attributes:
        training: The trained head with its per-epoch curves.
        sse: Per-chip sums of squared test errors (N,).
        pixels: Per-chip valid target pixels (N,).
        rmse: RMSE per chip averaged over chips, the headline.
        rmse_pooled: RMSE over all valid test pixels.
        ci: Bootstrap interval of ``rmse`` over test chips.
        ci_pooled: Bootstrap interval of ``rmse_pooled`` over test chips.
        feature_dim: Channels of the stored embeddings.
        n_train: Training samples after label subsampling.
        n_val: Validation samples.
        n_test: Test samples.
    """

    training: HeadTrainingResult
    sse: torch.Tensor
    pixels: torch.Tensor
    rmse: float
    rmse_pooled: float
    ci: tuple[float, float]
    ci_pooled: tuple[float, float]
    feature_dim: int
    n_train: int
    n_val: int
    n_test: int


def fit_and_score_regression(
    cfg: RunConfig, directory: Path, subset: np.ndarray, dataset: type[BenchDataset]
) -> RegressionOutcome:
    """Train a regression head on the stored embeddings and score the test split with RMSE."""
    device = torch.device(cfg.runtime.device)
    recipe = head_recipe(cfg, dataset, task="regression")
    fitted = _fit_head(cfg, directory, subset, dataset)
    with torch.autocast(
        device.type, dtype=torch.float16, enabled=recipe.amp and device.type == "cuda"
    ):
        sse, pixels = sample_squared_errors(
            fitted.training.head, fitted.test, batch_size=recipe.batch_size, device=device
        )
    n_boot, seed = cfg.classification.bootstrap_samples, cfg.runtime.seed
    return RegressionOutcome(
        training=fitted.training,
        sse=sse,
        pixels=pixels,
        rmse=per_sample_rmse(sse, pixels),
        rmse_pooled=pooled_rmse(sse, pixels),
        ci=bootstrap_rmse(sse, pixels, pooled=False, n_boot=n_boot, seed=seed),
        ci_pooled=bootstrap_rmse(sse, pixels, pooled=True, n_boot=n_boot, seed=seed),
        feature_dim=fitted.feature_dim,
        n_train=fitted.n_train,
        n_val=fitted.n_val,
        n_test=len(fitted.test),
    )


def _scheduled_learning_rates(recipe: HeadRecipe) -> list[float]:
    """Return the learning rate of each epoch, or each step under a step budget.

    The head-training schedule is replayed on a dummy parameter.
    """
    parameter = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.AdamW([parameter], lr=recipe.learning_rate)
    scheduler = _scheduler(optimizer, recipe)
    rates = []
    for _ in range(recipe.schedule_length):
        rates.append(float(optimizer.param_groups[0]["lr"]))
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
    return rates


def _record_curves(
    cfg: RunConfig, meta: dict[str, object], recipe: HeadRecipe, training: HeadTrainingResult
) -> None:
    """Append one curve line per validation to ``output.epoch_metrics`` when it is set.

    Segmentation heads record ``val_miou`` and regression heads ``val_rmse``. Under an epoch
    budget each line is an epoch with that epoch's learning rate. Under a step budget, ``epoch``
    counts validations from one, ``step`` holds the optimizer steps completed, ``train_loss``
    averages the steps since the previous validation, and ``lr`` is the rate of the last of
    them; the ``selected`` line also carries the restored ``step``.
    """
    if cfg.output.epoch_metrics is None:
        return
    regression = recipe.task == "regression"
    identity_keys = ("dataset", "name", "bands", "partition", "image_size", "seed", "config_hash")
    method = REGRESSION_METHOD if regression else METHOD
    identity = {key: meta[key] for key in identity_keys} | {"method": method}
    writer = EpochMetricsWriter(Path(cfg.output.epoch_metrics), identity)
    val_metric = REGRESSION_SELECTION_METRIC if regression else "val_miou"
    scores = training.val_rmse if regression else training.val_miou
    rates = _scheduled_learning_rates(recipe)
    if training.val_steps:
        rates = [rates[step - 1] for step in training.val_steps]
    curves = zip(training.train_loss, scores, rates, strict=True)
    for epoch, (loss, score, lr) in enumerate(curves, start=1):
        _at_step(writer, training, epoch).head_epoch(
            epoch, train_loss=loss, val_metric=val_metric, val_value=score, lr=lr
        )
    _at_step(writer, training, training.best_epoch).selected(
        training.best_epoch,
        scores[training.best_epoch - 1],
        val_metric=val_metric,
        lr=recipe.learning_rate,
        weight_decay=recipe.weight_decay,
    )


def _at_step(
    writer: EpochMetricsWriter, training: HeadTrainingResult, validation: int
) -> EpochMetricsWriter:
    """Return ``writer`` adding the ``step`` of a validation (from one) under a step budget.

    The returned writer keeps the ``run_id``, so all lines of one fit stay joined.
    """
    if not training.val_steps:
        return writer
    identity = {**writer.identity, "step": training.val_steps[validation - 1]}
    return dataclasses.replace(writer, identity=identity)


def _budget_cells(cfg: RunConfig, training: HeadTrainingResult) -> dict[str, str | None]:
    """Return the ``epochs`` and ``best_val_epoch`` cells of a temporal row.

    Under a step budget ``epochs`` stays empty and ``best_val_epoch`` is the restored step.
    """
    if training.best_step is None:
        return {
            "epochs": format_setup_value(cfg.segmentation.epochs),
            "best_val_epoch": format_setup_value(training.best_epoch),
        }
    return {"epochs": None, "best_val_epoch": format_setup_value(training.best_step)}


def temporal_result(
    cfg: RunConfig, meta: dict[str, object], outcome: TemporalOutcome
) -> TemporalResult:
    """Return the result row of a scored temporal run."""
    temporal = cfg.temporal
    assert temporal is not None
    training = outcome.training
    budget = _budget_cells(cfg, training)
    setup = segmentation_setup_columns(cfg.segmentation) | {
        "decoder": temporal.decoder,
        "epochs": budget["epochs"],
    }
    columns: dict[str, Any] = {**meta, **setup, **temporal_setup_columns(temporal)}
    return TemporalResult(
        **columns,
        method=METHOD,
        metric_name="mIoU",
        metric_value=outcome.miou,
        ci_lower=outcome.ci[0],
        ci_upper=outcome.ci[1],
        feature_dim=outcome.feature_dim,
        best_lr=cfg.segmentation.learning_rate,
        best_batch_size=cfg.segmentation.batch_size,
        n_train=outcome.n_train,
        n_val=outcome.n_val,
        n_test=outcome.n_test,
        best_val_epoch=budget["best_val_epoch"],
        best_val_miou=format_setup_value(training.val_miou[training.best_epoch - 1]),
    )


def regression_results(
    cfg: RunConfig, meta: dict[str, object], outcome: RegressionOutcome
) -> list[TemporalResult]:
    """Return the ``RMSE`` (headline) and ``RMSE_pooled`` rows of a scored regression run.

    ``best_val_miou`` stays empty; ``output.epoch_metrics`` records the validation RMSE curve.
    """
    temporal = cfg.temporal
    assert temporal is not None
    budget = _budget_cells(cfg, outcome.training)
    setup = segmentation_setup_columns(cfg.segmentation) | {
        "decoder": temporal.decoder,
        "selection_metric": REGRESSION_SELECTION_METRIC,
        "epochs": budget["epochs"],
    }
    scores = (
        (REGRESSION_METRIC, outcome.rmse, outcome.ci),
        (POOLED_REGRESSION_METRIC, outcome.rmse_pooled, outcome.ci_pooled),
    )
    columns: dict[str, Any] = {**meta, **setup, **temporal_setup_columns(temporal)}
    return [
        TemporalResult(
            **columns,
            method=REGRESSION_METHOD,
            metric_name=metric_name,
            metric_value=value,
            ci_lower=ci[0],
            ci_upper=ci[1],
            feature_dim=outcome.feature_dim,
            best_lr=cfg.segmentation.learning_rate,
            best_batch_size=cfg.segmentation.batch_size,
            n_train=outcome.n_train,
            n_val=outcome.n_val,
            n_test=outcome.n_test,
            best_val_epoch=budget["best_val_epoch"],
        )
        for metric_name, value, ci in scores
    ]


def run_temporal_dataset(
    cfg: RunConfig, ds_name: str, csv_path: Path, completed: set[tuple[str, ...]]
) -> None:
    """Evaluate one dataset with the temporal protocol unless resume finds its row.

    Args:
        cfg: The run configuration, before dataset resolution.
        ds_name: Dataset name.
        csv_path: Temporal results CSV; sidecars and label subsets are stored beside it.
        completed: Resume keys of stored rows; empty unless ``output.resume`` is set.
    """
    from geo_eval_harness.main import dataset_metadata

    dataset = get_bench_dataset_class(ds_name)
    cfg, preset = resolve_run_config(cfg, ds_name)
    validate_temporal_setup(cfg, preset, dataset)
    temporal = cfg.temporal
    assert temporal is not None
    meta: dict[str, object] = {
        **dataset_metadata(cfg, ds_name, dataset, preset, temporal_config_hash(cfg, preset)),
        "merge_val": False,
    }
    method = REGRESSION_METHOD if dataset.task == "regression" else METHOD
    if temporal_row_key(meta | {"method": method}) in completed:
        logger.info("[%s] Resume: the temporal row is already stored", ds_name)
        return
    directory = encode_dataset(cfg, preset, ds_name, str(meta["normalization"]))
    n_train = len(load_split(directory, "train"))
    subset = label_subset(
        csv_path.parent / "label_subsets", ds_name, n_train, temporal.label_ratio, cfg.runtime.seed
    )
    if dataset.task == "regression":
        regression = fit_and_score_regression(cfg, directory, subset, dataset)
        _record_curves(cfg, meta, head_recipe(cfg, dataset, task="regression"), regression.training)
        _write_regression(cfg, meta, csv_path, regression, n_train)
        return
    outcome = fit_and_score(cfg, directory, subset, dataset)
    _record_curves(cfg, meta, head_recipe(cfg, dataset), outcome.training)
    result = temporal_result(cfg, meta, outcome)
    write_temporal_result(
        csv_path,
        result,
        confusion=outcome.confusions.sum(dim=0),
        sample_miou=outcome.sample_miou,
    )
    logger.info(
        "[%s] Temporal test mIoU %.4f (per-sample %.4f, %d/%d training samples)",
        ds_name,
        outcome.miou,
        float(outcome.sample_miou.nanmean()),
        outcome.n_train,
        n_train,
    )


def _write_regression(
    cfg: RunConfig,
    meta: dict[str, object],
    csv_path: Path,
    outcome: RegressionOutcome,
    n_train: int,
) -> None:
    """Append the rows of a scored regression run with their sidecar."""
    write_temporal_regression_result(
        csv_path,
        regression_results(cfg, meta, outcome),
        sample_rmse=sample_rmses(outcome.sse, outcome.pixels),
        sample_pixels=outcome.pixels,
    )
    logger.info(
        "[%s] Temporal test RMSE %.4f (pooled %.4f, %d/%d training samples)",
        meta["dataset"],
        outcome.rmse,
        outcome.rmse_pooled,
        outcome.n_train,
        n_train,
    )


def run_temporal(cfg: RunConfig, dataset_names: Sequence[str], csv_path: Path) -> None:
    """Evaluate every dataset of a run with a ``temporal`` section.

    Args:
        cfg: The run configuration with a resolved ``runtime.device``.
        dataset_names: Datasets to evaluate, in order.
        csv_path: Temporal results CSV, normally ``<output root>/temporal/<model name>.csv``.
    """
    completed = completed_temporal_keys(csv_path) if cfg.output.resume else set()
    for ds_name in dataset_names:
        run_temporal_dataset(cfg, ds_name, csv_path, completed)
