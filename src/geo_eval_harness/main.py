"""Benchmark script for geo-eval-harness."""

import logging
import os
from collections.abc import Callable, Iterator, Mapping, Sequence, Sized
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, NotRequired, TypedDict

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm.auto import tqdm

from geo_eval_harness.calibration import (
    apply_temperature,
    compute_calibration_metrics,
    fit_temperature,
)
from geo_eval_harness.config.presets import (
    NORMALIZATIONS,
    ModelPreset,
    build_model,
    load_model_preset,
    recorded_normalization,
    resolve_run_config,
)
from geo_eval_harness.config.run import RunConfig
from geo_eval_harness.config.schema import resolve_output_path
from geo_eval_harness.datasets import (
    BenchDataset,
    get_bench_dataset_class,
    get_datasets,
    list_datasets,
)
from geo_eval_harness.devices import resolve_device
from geo_eval_harness.epoch_metrics import EpochMetricsWriter
from geo_eval_harness.few_shot import few_shot_indices, stratified_bootstrap_indices
from geo_eval_harness.intrinsic_dim import (
    FEATURE_SPECTRUM_METRICS,
    DegenerateManifoldError,
    DegenerateSpectrumError,
    compute_feature_spectrum,
    compute_intrinsic_dim,
)
from geo_eval_harness.knn import KNNClassifier
from geo_eval_harness.linear import LogisticRegression
from geo_eval_harness.model_profile import ProfileTiming, measure_cpu_throughput, measure_profile
from geo_eval_harness.models.interface import BenchModel
from geo_eval_harness.results import (
    EvaluationResult,
    FewShotResult,
    ResampleResult,
    append_rows_atomic,
    bootstrap_accuracy,
    bootstrap_map,
    bootstrap_miou,
    format_setup_value,
    model_results_path,
    per_class_iou,
    segmentation_setup_columns,
)
from geo_eval_harness.resume import (
    FEW_SHOT_KEY_COLS,
    KEY_COLS,
    DatasetRunPlan,
    ResumeState,
    few_shot_config_hash,
    filter_completed_metric_rows,
    load_completed,
    normalize_bands_value,
    plan_dataset_run,
    resample_config_hash,
    resume_config_hash,
)
from geo_eval_harness.utils import (
    FeatureSplit,
    FeatureSplits,
    extract_features,
    standardize_features,
)

if TYPE_CHECKING:
    from geo_eval_harness.datasets.sample_cache import BatchLoader
    from geo_eval_harness.segmentation_task import EpochRecord, SegMetrics

logger = logging.getLogger(__name__)

#: Per-model output directory of each kind of result row.
type OutputKind = Literal["models", "profiles", "intrinsic_dim", "few_shot", "resample"]


class ResultMetadata(TypedDict):
    """Dataset and model fields shared by every result in a run."""

    dataset: str
    seed: int
    model: str
    name: str
    normalization: str
    image_size: int | None
    interpolation: str
    partition: str
    bands: str
    num_classes: int
    config_hash: str
    c_range_start: float
    c_range_stop: float
    c_range_num: int
    merge_val: bool
    bootstrap: int
    res: float | None
    pool: str | None
    feature_dim: NotRequired[int]
    n_train: NotRequired[int]
    n_val: NotRequired[int]
    n_test: NotRequired[int]


class LinearFields(TypedDict):
    """Result fields of one linear probe fitted by :func:`evaluate_logistic`."""

    metric_value: float
    ci_lower: float
    ci_upper: float
    best_c: float
    ece: float
    rms_ce: float
    mce: float
    ece_ts: float | None
    rms_ce_ts: float | None
    mce_ts: float | None
    temperature: float | None
    calibration_n_bins: int


@dataclass(frozen=True)
class LoaderSplits[L]:
    """Data loaders for training, validation, and testing."""

    train: L
    val: L
    test: L


class SegmentationOutcome(NamedTuple):
    """Test metrics and training summary from :func:`evaluate_segmentation`."""

    metrics: "SegMetrics"
    feature_dim: int
    lr: float | None
    batch_size: int | None
    best_epoch: int | None
    best_val_miou: float | None
    weight_decay: float | None = None
    class_ious: list[float] | None = None


def embed_split(
    model: BenchModel,
    dataloader: DataLoader[Any],
    device: torch.device,
    *,
    verbose: bool,
    split: str = "",
) -> tuple[np.ndarray, np.ndarray]:
    """Extract feature embeddings and labels from a data split."""
    description = f"Extracting ({split})" if split else "Extracting"
    return extract_features(
        model, dataloader, device, transforms=None, description=description if verbose else None
    )


def evaluate_knn(
    train: FeatureSplit[np.ndarray],
    test: FeatureSplit[np.ndarray],
    cfg: RunConfig,
    device: str,
    n_neighbors: int = 5,
) -> tuple[float, float, float, dict[str, float], int]:
    """Evaluate KNN, using the label shape to select single-label or multilabel scoring.

    Returns:
        Primary metric and bootstrap bounds, calibration (ECE/RMS-CE/MCE), and bin count.
        The default bin count is ``n_neighbors + 1``.
    """
    x_train, y_train = train.features, train.labels
    x_test, y_test = test.features, test.labels
    seed, n_bootstrap = cfg.runtime.seed, cfg.classification.bootstrap_samples
    calibration_n_bins = cfg.classification.calibration.n_bins_knn
    n_bins = calibration_n_bins if calibration_n_bins is not None else n_neighbors + 1
    multi_label = y_train.ndim == 2
    clf = KNNClassifier(n_neighbors=n_neighbors, device=device)
    clf.fit(x_train, y_train)

    logger.info(
        "[KNN] Fit k=%s (train=%s, test=%s, boot=%s)",
        n_neighbors,
        len(x_train),
        len(x_test),
        n_bootstrap,
    )
    y_scores = clf.predict_proba(x_test)
    if multi_label:
        metric, lo, hi = bootstrap_map(y_test, y_scores, n_boot=n_bootstrap, seed=seed)
    else:
        preds = clf.predict(x_test)
        metric, lo, hi = bootstrap_accuracy(y_test, preds, n_boot=n_bootstrap, seed=seed)
    logger.info("[KNN] Test score=%.4f (CI %.4f-%.4f)", metric, lo, hi)

    calibration = compute_calibration_metrics(
        y_test, y_scores, multi_label=multi_label, n_bins=n_bins
    )
    logger.info(
        "[KNN] Calibration (n_bins=%s) ECE=%.4f RMS-CE=%.4f MCE=%.4f",
        n_bins,
        calibration["ece"],
        calibration["rms_ce"],
        calibration["mce"],
    )
    return metric, lo, hi, calibration, n_bins


class LinearProbeDivergedError(RuntimeError):
    """Raised when no C in the sweep produces a finite validation score."""


def select_logistic_c(
    train: FeatureSplit[torch.Tensor],
    val: FeatureSplit[np.ndarray],
    c_values: Sequence[float],
    cfg: RunConfig,
) -> float:
    """Choose C by validation accuracy or micro average precision."""
    x_train, y_train = train.features, train.labels
    x_val, y_val = torch.from_numpy(val.features), val.labels
    seed, device, verbose = cfg.runtime.seed, cfg.runtime.device, cfg.runtime.verbose
    from sklearn.metrics import accuracy_score, average_precision_score

    multi_label = y_train.ndim == 2
    label_tag = "LogReg-ML" if multi_label else "LogReg"
    best_c: float | None = None
    best_val_score = -1.0
    logger.info(
        "[%s] C sweep start over %s values (train=%s, val=%s)",
        label_tag,
        len(c_values),
        len(x_train),
        len(x_val),
    )

    for idx, c in enumerate(tqdm(c_values, desc="C values", disable=not verbose)):
        model = LogisticRegression(
            C=c,
            max_iter=2000,
            tol=1e-6,
            random_state=seed,
            device=device,
            multi_label=multi_label,
        )
        model.fit(x_train, y_train)

        val_scores = model.predict_proba(x_val)
        if not np.all(np.isfinite(val_scores)):
            val_metric = float("-inf")
        elif multi_label:
            val_metric = float(average_precision_score(y_val, val_scores, average="micro"))
        else:
            val_pred = model.predict(x_val)
            val_metric = accuracy_score(y_val, val_pred)

        if idx < 10 or idx % 50 == 0:
            logger.info("[%s] C=%.4g val_score=%.4f", label_tag, c, val_metric)
        if val_metric > best_val_score:
            best_val_score = val_metric
            best_c = c

    if best_c is None:
        raise LinearProbeDivergedError(
            f"Every candidate C in {list(c_values)} produced a non-finite val score; "
            "features are unusable for a linear probe at any regularization strength tried."
        )
    logger.info("[%s] Best C=%.4g val_score=%.4f", label_tag, best_c, best_val_score)
    return best_c


def calibrate_logistic(
    model: LogisticRegression,
    val: FeatureSplit[np.ndarray],
    test: FeatureSplit[np.ndarray],
    n_bins: int,
) -> dict[str, float | None]:
    """Fit temperature on validation logits and calibrate test probabilities."""
    x_val, y_val = torch.from_numpy(val.features), val.labels
    x_test, y_test = torch.from_numpy(test.features), test.labels
    multi_label = y_val.ndim == 2
    class_labels = None if multi_label else model.classes_
    val_logits = model.decision_function(x_val)
    test_logits = model.decision_function(x_test)
    temperature = fit_temperature(
        val_logits, y_val, multi_label=multi_label, class_labels=class_labels
    )
    test_scores_ts = apply_temperature(test_logits, temperature, multi_label=multi_label)
    cal_ts = compute_calibration_metrics(
        y_test,
        test_scores_ts,
        multi_label=multi_label,
        n_bins=n_bins,
        class_labels=class_labels,
    )
    return {
        "ece_ts": cal_ts["ece"],
        "rms_ce_ts": cal_ts["rms_ce"],
        "mce_ts": cal_ts["mce"],
        "temperature": temperature,
    }


def fit_and_score_logistic(
    train: FeatureSplit[torch.Tensor],
    test: FeatureSplit[np.ndarray],
    c: float,
    cfg: RunConfig,
) -> tuple[LogisticRegression, float, float, float, dict[str, float]]:
    """Fit a probe with ``c`` and score the test split; 2-D labels select multilabel scoring.

    Returns:
        The fitted probe, the primary metric with its bootstrap bounds, and raw calibration.

    Raises:
        LinearProbeDivergedError: If the probe produces non-finite test scores.
    """
    seed = cfg.runtime.seed
    multi_label = train.labels.ndim == 2
    model = LogisticRegression(
        C=c,
        max_iter=4000,
        tol=1e-6,
        random_state=seed,
        device=cfg.runtime.device,
        multi_label=multi_label,
    )
    model.fit(train.features, train.labels)

    x_test, y_test = torch.from_numpy(test.features), test.labels
    n_bootstrap = cfg.classification.bootstrap_samples
    test_scores = model.predict_proba(x_test)
    if not np.all(np.isfinite(test_scores)):
        raise LinearProbeDivergedError("The refitted linear probe produced non-finite test scores.")
    if multi_label:
        metric, lo, hi = bootstrap_map(y_test, test_scores, n_boot=n_bootstrap, seed=seed)
    else:
        test_preds = model.predict(x_test)
        metric, lo, hi = bootstrap_accuracy(y_test, test_preds, n_boot=n_bootstrap, seed=seed)

    calibration = compute_calibration_metrics(
        y_test,
        test_scores,
        multi_label=multi_label,
        n_bins=cfg.classification.calibration.n_bins_linear,
        class_labels=None if multi_label else model.classes_,
    )
    return model, metric, lo, hi, calibration


def evaluate_logistic(
    splits: FeatureSplits[np.ndarray],
    c_values: Sequence[float],
    cfg: RunConfig,
) -> tuple[float, float, float, float, dict[str, float], dict[str, float | None]]:
    """Select C on validation data, refit, and score the test split.

    The label shape selects single-label or multilabel scoring.

    Returns:
        Primary metric and bootstrap bounds, selected ``C``, and raw and scaled calibration.
        Scaled calibration includes the fitted temperature.
        Its values are ``None`` when scaling is disabled or ``merge_val`` is true.
    """
    x_train, y_train = splits.train.features, splits.train.labels
    x_val, y_val = splits.val.features, splits.val.labels
    merge_val = cfg.classification.linear.refit_train_val
    calibration_cfg = cfg.classification.calibration
    calibration_n_bins = calibration_cfg.n_bins_linear
    temp_scale = calibration_cfg.temp_scale
    multi_label = y_train.ndim == 2
    label_tag = "LogReg-ML" if multi_label else "LogReg"
    label_dtype = torch.float32 if multi_label else torch.long
    train = FeatureSplit(torch.from_numpy(x_train), torch.from_numpy(y_train).to(label_dtype))

    best_c = select_logistic_c(train, splits.val, c_values, cfg)

    final = train
    if merge_val:
        final = FeatureSplit(
            torch.from_numpy(np.concatenate([x_train, x_val], axis=0)),
            torch.from_numpy(np.concatenate([y_train, y_val], axis=0)).to(label_dtype),
        )

    final_model, metric, lo, hi, calibration = fit_and_score_logistic(
        final, splits.test, best_c, cfg
    )

    calibration_ts: dict[str, float | None] = {
        "ece_ts": None,
        "rms_ce_ts": None,
        "mce_ts": None,
        "temperature": None,
    }
    if temp_scale and not merge_val:
        calibration_ts = calibrate_logistic(
            final_model, splits.val, splits.test, calibration_n_bins
        )
    elif temp_scale and merge_val:
        logger.warning(
            "[%s] Skipping temperature scaling because merge_val=true leaves no held-out "
            "calibration split.",
            label_tag,
        )

    logger.info(
        "[%s] Test score=%.4f (CI %.4f-%.4f) using C=%.4g; train_final=%s test=%s",
        label_tag,
        metric,
        lo,
        hi,
        best_c,
        len(final.features),
        len(splits.test.features),
    )
    logger.info(
        "[%s] Calibration (n_bins=%s) ECE=%.4f RMS-CE=%.4f MCE=%.4f",
        label_tag,
        calibration_n_bins,
        calibration["ece"],
        calibration["rms_ce"],
        calibration["mce"],
    )
    if calibration_ts["temperature"] is not None:
        logger.info(
            "[%s] Post-TS T=%.3f ECE=%.4f RMS-CE=%.4f MCE=%.4f",
            label_tag,
            calibration_ts["temperature"],
            calibration_ts["ece_ts"],
            calibration_ts["rms_ce_ts"],
            calibration_ts["mce_ts"],
        )
    return metric, lo, hi, float(best_c), calibration, calibration_ts


def _linear_probe_fields(
    splits: FeatureSplits[np.ndarray], c_values: Sequence[float], cfg: RunConfig
) -> LinearFields:
    """Run :func:`evaluate_logistic` and return its results as row fields."""
    metric, lo, hi, best_c, calibration, calibration_ts = evaluate_logistic(splits, c_values, cfg)
    return LinearFields(
        metric_value=metric,
        ci_lower=lo,
        ci_upper=hi,
        best_c=best_c,
        ece=calibration["ece"],
        rms_ce=calibration["rms_ce"],
        mce=calibration["mce"],
        ece_ts=calibration_ts["ece_ts"],
        rms_ce_ts=calibration_ts["rms_ce_ts"],
        mce_ts=calibration_ts["mce_ts"],
        temperature=calibration_ts["temperature"],
        calibration_n_bins=cfg.classification.calibration.n_bins_linear,
    )


def _degenerate_nan(
    measurement: str, split_name: str, common_meta: ResultMetadata, exc: ValueError
) -> float:
    """Warn about degenerate features and return the NaN recorded for the measurement."""
    logger.warning(
        "[intrinsic-dim] %s split=%s model=%s dataset=%s bands=%s norm=%s: degenerate features, writing NaN. Diagnostic: %s",
        measurement,
        split_name,
        common_meta.get("model"),
        common_meta.get("dataset"),
        common_meta.get("bands"),
        common_meta.get("normalization"),
        exc,
    )
    return float("nan")


def intrinsic_dim_metrics(
    X: np.ndarray,
    split_name: str,
    cfg: RunConfig,
    common_meta: ResultMetadata,
    only_metrics: frozenset[str] | None,
) -> dict[str, float]:
    """Return one split's ``id_<estimator>_<split>`` and ``spectrum_<metric>_<split>`` values.

    Each estimator runs independently, so one degenerate estimate keeps the others.
    """
    id_cfg = cfg.intrinsic_dim
    max_samples, seed = id_cfg.max_samples, cfg.runtime.seed

    def wanted(metric_name: str) -> bool:
        return only_metrics is None or metric_name in only_metrics

    values: dict[str, float] = {}
    for est_name in id_cfg.estimators:
        metric_name = f"id_{est_name}_{split_name}"
        if not wanted(metric_name):
            continue
        try:
            values[metric_name] = compute_intrinsic_dim(
                X,
                estimators=[est_name],
                device=id_cfg.device or cfg.runtime.device,
                max_samples=max_samples,
                seed=seed,
            )[est_name]
        except DegenerateManifoldError as exc:  # allow-except: Degenerate features produce NaN.
            values[metric_name] = _degenerate_nan(est_name, split_name, common_meta, exc)

    spectrum_names = {
        metric: f"spectrum_{metric}_{split_name}" for metric in FEATURE_SPECTRUM_METRICS
    }
    if not any(wanted(name) for name in spectrum_names.values()):
        return values
    try:
        spectrum = compute_feature_spectrum(X, max_samples=max_samples, seed=seed)
    except DegenerateSpectrumError as exc:  # allow-except: Degenerate features produce NaN.
        nan = _degenerate_nan("spectrum", split_name, common_meta, exc)
        spectrum = dict.fromkeys(FEATURE_SPECTRUM_METRICS, nan)
    values.update(
        (name, spectrum[metric]) for metric, name in spectrum_names.items() if wanted(name)
    )
    return values


def evaluate_intrinsic_dim(
    splits: dict[str, np.ndarray],
    cfg: RunConfig,
    common_meta: ResultMetadata,
    only_metrics: frozenset[str] | None = None,
) -> list[dict[str, Any]]:
    """Return intrinsic-dimension and centered feature-spectrum results for selected splits.

    Each estimator produces an ``id_<estimator>_<split>`` row.
    The five spectrum diagnostics produce ``spectrum_<metric>_<split>`` rows.
    All rows use ``method="intrinsic_dim"``.

    ``only_metrics`` selects unfinished metrics on resume. ``None`` computes everything.
    """
    id_cfg = cfg.intrinsic_dim
    rows: list[dict[str, Any]] = []
    for split_name in id_cfg.splits:
        if split_name not in splits:
            logger.warning("[intrinsic-dim] unknown split '%s', skipping", split_name)
            continue
        X = splits[split_name]
        logger.info(
            "[intrinsic-dim] split=%s X%s estimators=%s device=%s",
            split_name,
            X.shape,
            id_cfg.estimators,
            id_cfg.device or cfg.runtime.device,
        )
        values = intrinsic_dim_metrics(X, split_name, cfg, common_meta, only_metrics)
        rows.extend(
            EvaluationResult(
                **common_meta, method="intrinsic_dim", metric_name=name, metric_value=value
            ).to_row()
            for name, value in values.items()
        )
    return rows


def evaluate_profile(
    model: BenchModel,
    sample_loader: DataLoader[Any],
    cfg: RunConfig,
    common_meta: ResultMetadata,
) -> list[dict[str, Any]]:
    """Measure backbone throughput, memory, and parameter count as CSV rows.

    One row per metric, with ``method="profile"``.

    ``cfg.profile.cpu_throughput.enabled`` adds CPU metrics with a ``_cpu`` suffix.
    Its ``time_budget_s`` setting bounds the extra measurement.
    """
    device = torch.device(cfg.runtime.device)
    profile_cfg = cfg.profile
    n_warmup, n_measure = profile_cfg.n_warmup, profile_cfg.n_measure
    cpu_cfg = profile_cfg.cpu_throughput
    batch = next(iter(sample_loader))
    sample = batch["image"].to(device)
    doy = batch.get("doy")

    metrics = measure_profile(
        model, sample, device, n_warmup=n_warmup, n_measure=n_measure, doy=doy
    )

    if cpu_cfg.enabled:
        metrics.update(
            measure_cpu_throughput(
                model,
                sample,
                timing=ProfileTiming(
                    batch_size=cpu_cfg.batch_size,
                    n_warmup=cpu_cfg.n_warmup,
                    n_measure=cpu_cfg.n_measure,
                ),
                time_budget_s=cpu_cfg.time_budget_s,
                doy=doy,
            )
        )

    # None means the measurement is unavailable or exceeded its time budget.
    return [
        EvaluationResult(
            **common_meta, method="profile", metric_name=name, metric_value=float(value)
        ).to_row()
        for name, value in metrics.items()
        if value is not None
    ]


def evaluate_segmentation(
    model: torch.nn.Module,
    loaders: "LoaderSplits[BatchLoader]",
    cfg: RunConfig,
    num_classes: int,
    *,
    on_epoch: "Callable[[EpochRecord], None] | None" = None,
) -> SegmentationOutcome:
    """Train a segmentation head, optionally with LoRA backbone adapters, and evaluate test mIoU.

    Frozen-backbone features can be cached to avoid recomputing them each epoch.

    Args:
        model: Backbone to probe.
        loaders: Train, validation, and test loaders.
        cfg: Resolved run configuration.
        num_classes: Number of segmentation classes.
        on_epoch: Called with each epoch's record before epoch selection.

    Returns:
        Test metrics with the feature dimension, learning rate, batch size, and selected epoch.
    """
    train_loader, val_loader, test_loader = loaders.train, loaders.val, loaders.test
    if val_loader is None or len(val_loader) == 0:
        raise ValueError("Segmentation benchmarks require a non-empty validation loader.")
    device = torch.device(cfg.runtime.device)
    seed, verbose = cfg.runtime.seed, cfg.runtime.verbose
    from geo_eval_harness.segmentation_task import (
        SweepSegmentationSolver,
        build_seg_probe_and_solver,
    )

    seg_cfg = cfg.segmentation
    epochs, probe_batch_size, lr = seg_cfg.epochs, seg_cfg.batch_size, seg_cfg.learning_rate
    use_cache = seg_cfg.uses_feature_cache
    cache_dtype = {"float16": torch.float16, "float32": torch.float32}[seg_cfg.cache_dtype]

    probe, solver = build_seg_probe_and_solver(model, num_classes, seg_cfg, device)
    if use_cache:
        logger.info("Caching backbone features for train and val splits...")
        train_cache = probe.extract_segmentation_features(train_loader, cache_dtype=cache_dtype)
        val_cache = probe.extract_segmentation_features(val_loader, cache_dtype=cache_dtype)
        test_cache = probe.extract_segmentation_features(test_loader, cache_dtype=cache_dtype)
        if seg_cfg.feature_standardize:
            probe.fit_standardizer(train_cache)
        solver.fit_cached(
            train_cache=train_cache,
            val_cache=val_cache,
            batch_size=probe_batch_size,
            epochs=epochs,
            verbose=verbose,
            on_epoch=on_epoch,
        )
        eval_result = solver.evaluate_cached(
            test_cache,
            batch_size=probe_batch_size,
            collect_confusions=True,
        )
    else:
        if seg_cfg.feature_standardize:
            probe.fit_standardizer(train_loader)
        solver.fit(
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=epochs,
            verbose=verbose,
            on_epoch=on_epoch,
        )
        eval_result = solver.evaluate(
            test_loader,
            collect_confusions=True,
        )
    actual_batch_size = probe_batch_size if use_cache else int(train_loader.batch_size or 1)

    assert isinstance(eval_result, tuple)
    metrics, confusion_matrices = eval_result
    metrics["ci_lower"], metrics["ci_upper"] = bootstrap_miou(
        confusion_matrices,
        n_boot=cfg.classification.bootstrap_samples,
        seed=seed,
    )
    class_ious = None
    if cfg.output.per_class_iou:
        class_ious = per_class_iou(confusion_matrices.sum(dim=0)).tolist()
    weight_decay = seg_cfg.weight_decay
    if isinstance(solver, SweepSegmentationSolver):
        lr, weight_decay = solver.selected_lr, solver.selected_weight_decay
    return SegmentationOutcome(
        metrics=metrics,
        feature_dim=sum(probe.channels_list),
        lr=lr,
        batch_size=actual_batch_size,
        best_epoch=solver.best_epoch,
        best_val_miou=solver.best_val_score,
        weight_decay=weight_decay,
        class_ious=class_ious,
    )


def run_segmentation(
    cfg: RunConfig,
    model: BenchModel,
    loaders: "LoaderSplits[BatchLoader]",
    common_meta: ResultMetadata,
) -> Iterator[list[dict[str, Any]]]:
    """Yield the completed segmentation probe measurement."""
    train_loader, val_loader, test_loader = loaders.train, loaders.val, loaders.test
    train_dataset = train_loader.dataset
    assert isinstance(train_dataset, Sized)
    num_classes = common_meta["num_classes"]
    assert isinstance(val_loader.dataset, Sized)
    assert isinstance(test_loader.dataset, Sized)
    writer = _epoch_metrics_writer(cfg, common_meta)
    outcome = evaluate_segmentation(
        model, loaders, cfg, num_classes, on_epoch=None if writer is None else writer.epoch
    )
    if writer is not None:
        writer.selected(
            outcome.best_epoch,
            outcome.best_val_miou,
            lr=outcome.lr,
            weight_decay=outcome.weight_decay,
        )
    metrics = outcome.metrics

    segmentation_meta: ResultMetadata = {
        **common_meta,
        "merge_val": False,
        "feature_dim": outcome.feature_dim,
        "n_train": len(train_dataset),
        "n_val": len(val_loader.dataset),
        "n_test": len(test_loader.dataset),
    }
    row = EvaluationResult(
        **segmentation_meta,
        method=cfg.segmentation.method,
        metric_name="mIoU",
        metric_value=metrics["mIoU"],
        ci_lower=metrics["ci_lower"],
        ci_upper=metrics["ci_upper"],
        best_lr=outcome.lr,
        best_batch_size=outcome.batch_size,
        fw_iou=metrics["fw_IoU"],
        precision=metrics["precision"],
        recall=metrics["recall"],
        f1=metrics["f1"],
        boundary_iou=metrics["boundary_IoU"],
        boundary_iou_width=int(metrics["boundary_IoU_width"]),
        best_val_epoch=format_setup_value(outcome.best_epoch),
        best_val_miou=format_setup_value(outcome.best_val_miou),
    )
    class_rows = [
        replace(
            row,
            metric_name=f"IoU_class_{index}",
            metric_value=value,
            ci_lower=float("nan"),
            ci_upper=float("nan"),
            fw_iou=None,
            precision=None,
            recall=None,
            f1=None,
            boundary_iou=None,
        )
        for index, value in enumerate(outcome.class_ious or [])
    ]
    setup = segmentation_setup_columns(cfg.segmentation)
    yield [result.to_row() | setup for result in (row, *class_rows)]


def _epoch_metrics_writer(cfg: RunConfig, common_meta: ResultMetadata) -> EpochMetricsWriter | None:
    """Return a per-epoch JSON Lines writer when ``output.epoch_metrics`` is set."""
    if cfg.output.epoch_metrics is None:
        return None
    identity_keys = ("dataset", "name", "bands", "partition", "image_size", "seed", "config_hash")
    identity = {key: common_meta[key] for key in identity_keys}
    identity["method"] = cfg.segmentation.method
    return EpochMetricsWriter(Path(cfg.output.epoch_metrics), identity)


def _held_out_accuracy(
    train: FeatureSplit[np.ndarray],
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    c: float,
    cfg: RunConfig,
) -> float | None:
    """Return pooled held-out accuracy over ``folds``, or ``None`` if a fold diverges."""
    x, y = train.features, train.labels
    correct = 0
    for fit_idx, held_idx in folds:
        model = LogisticRegression(
            C=c,
            max_iter=2000,
            tol=1e-6,
            random_state=cfg.runtime.seed,
            device=cfg.runtime.device,
        )
        model.fit(torch.from_numpy(x[fit_idx]), torch.from_numpy(y[fit_idx]).long())
        scores = model.predict_proba(torch.from_numpy(x[held_idx]))
        if not np.all(np.isfinite(scores)):
            return None
        assert model.classes_ is not None
        correct += int(np.sum(model.classes_[scores.argmax(axis=1)] == y[held_idx]))
    return correct / len(y)


def select_few_shot_c(
    train: FeatureSplit[np.ndarray],
    c_values: Sequence[float],
    cfg: RunConfig,
    *,
    shots: int,
    episode_seed: int,
) -> float:
    """Choose C by stratified ``min(shots, 5)``-fold cross-validation inside one episode.

    The highest pooled held-out accuracy wins. Ties, which are common with few held-out examples,
    go to the smallest C. Raises ``LinearProbeDivergedError`` if every candidate diverges.
    """
    from sklearn.model_selection import StratifiedKFold

    splitter = StratifiedKFold(n_splits=min(shots, 5), shuffle=True, random_state=episode_seed)
    folds = list(splitter.split(train.features, train.labels))
    best_c: float | None = None
    best_accuracy = -1.0
    for c in sorted(c_values):
        accuracy = _held_out_accuracy(train, folds, c, cfg)
        if accuracy is not None and accuracy > best_accuracy:
            best_accuracy, best_c = accuracy, c
    if best_c is None:
        raise LinearProbeDivergedError(
            f"Every candidate C in {list(c_values)} produced non-finite held-out scores."
        )
    return best_c


def _episode_scale(features: np.ndarray) -> float:
    """Return the root mean squared distance of an episode's training features from their mean."""
    centered = features - features.mean(axis=0)
    scale = float(np.sqrt(np.mean(np.sum(centered.astype(np.float64) ** 2, axis=1))))
    if not scale > 0:
        raise LinearProbeDivergedError("The episode's training features are all identical.")
    return scale


def evaluate_few_shot_episode(
    episode: FeatureSplits[np.ndarray],
    c_values: Sequence[float],
    cfg: RunConfig,
    *,
    shots: int,
    episode_seed: int,
) -> tuple[float, float, float, float, dict[str, float]]:
    """Fit a linear probe on one episode's training split and score the test split.

    Features are standardized with the episode's own statistics when ``feature_standardize`` is set,
    then divided by the episode scale so C has the same meaning for every model. C comes from
    :func:`select_few_shot_c`, or is ``few_shot.c`` for one shot.

    Returns:
        Accuracy and bootstrap bounds, the C used, and raw calibration.
    """
    if cfg.classification.feature_standardize:
        episode = standardize_features(episode)
    scale = _episode_scale(episode.train.features)
    train = FeatureSplit(episode.train.features / scale, episode.train.labels)
    test = FeatureSplit(episode.test.features / scale, episode.test.labels)
    if shots == 1:
        c = cfg.classification.few_shot.c
    else:
        c = select_few_shot_c(train, c_values, cfg, shots=shots, episode_seed=episode_seed)
    _, metric, lo, hi, calibration = fit_and_score_logistic(
        FeatureSplit(torch.from_numpy(train.features), torch.from_numpy(train.labels).long()),
        test,
        c,
        cfg,
    )
    return metric, lo, hi, float(c), calibration


def plan_few_shot_episodes(
    labels: np.ndarray, plan: DatasetRunPlan, common_meta: ResultMetadata
) -> dict[tuple[int, int], np.ndarray]:
    """Return the training indices of each pending few-shot episode, given every training label.

    A shot count above the smallest training class size is skipped with a warning.
    """
    if not plan.few_shot_episodes:
        return {}
    num_classes = common_meta["num_classes"]
    fewest = int(np.bincount(labels, minlength=num_classes)[:num_classes].min())
    episodes = sorted(plan.few_shot_episodes)
    for skipped in sorted({k for k, _ in episodes if k > fewest}):
        logger.warning(
            "[few-shot] dataset=%s: skipping %s-shot episodes; the smallest training class has %s "
            "examples",
            common_meta["dataset"],
            skipped,
            fewest,
        )
    return {
        (shots, seed): few_shot_indices(labels, shots, seed, num_classes)
        for shots, seed in episodes
        if shots <= fewest
    }


def evaluate_few_shot(  # noqa: PLR0913 - keep the CLI failure policy explicit
    train: FeatureSplit[np.ndarray],
    test: FeatureSplit[np.ndarray],
    episodes: Mapping[tuple[int, int], np.ndarray],
    cfg: RunConfig,
    plan: DatasetRunPlan,
    common_meta: ResultMetadata,
    *,
    strict: bool = False,
) -> Iterator[dict[str, Any]]:
    """Yield one row per planned few-shot episode from unstandardized features."""
    if not episodes:
        return
    c_values = _c_values(cfg)
    empty = FeatureSplit(train.features[:0], train.labels[:0])
    for (shots, episode_seed), indices in episodes.items():
        episode = FeatureSplits(
            FeatureSplit(train.features[indices], train.labels[indices]), empty, test
        )
        try:
            score, lo, hi, c, calibration = evaluate_few_shot_episode(
                episode, c_values, cfg, shots=shots, episode_seed=episode_seed
            )
        except LinearProbeDivergedError as exc:  # allow-except: Other episodes remain usable.
            if strict:
                raise
            logger.warning(
                "[few-shot] dataset=%s: skipping %s-shot episode %s, no usable probe: %s",
                common_meta["dataset"],
                shots,
                episode_seed,
                exc,
            )
            continue
        episode_meta: ResultMetadata = {
            **common_meta,
            "config_hash": plan.few_shot_hash,
            "merge_val": False,
            "n_train": len(indices),
            "n_val": 0,
        }
        yield FewShotResult(
            **episode_meta,
            method=cfg.classification.few_shot_method,
            metric_name=plan.metric_name,
            metric_value=score,
            ci_lower=lo,
            ci_upper=hi,
            best_c=c,
            ece=calibration["ece"],
            rms_ce=calibration["rms_ce"],
            mce=calibration["mce"],
            calibration_n_bins=cfg.classification.calibration.n_bins_linear,
            shots=shots,
            episode_seed=episode_seed,
        ).to_row()


def _c_values(cfg: RunConfig) -> list[float]:
    linear = cfg.classification.linear
    return (10 ** np.linspace(linear.c_log10_start, linear.c_log10_stop, linear.c_count)).tolist()


def run_few_shot_on_episode_samples(  # noqa: PLR0913 - keep the CLI failure policy explicit
    cfg: RunConfig,
    plan: DatasetRunPlan,
    model: BenchModel,
    loaders: LoaderSplits[DataLoader[Any]],
    train_labels: np.ndarray,
    common_meta: ResultMetadata,
    *,
    strict: bool = False,
) -> Iterator[tuple[OutputKind, list[dict[str, Any]]]]:
    """Score pending few-shot episodes, embedding only their training samples and the test split.

    ``train_labels`` lists every training label, so the episodes match those of a full run.

    Raises:
        ValueError: If ``train_labels`` disagree with the labels the training loader yields.
    """
    episodes = plan_few_shot_episodes(train_labels, plan, common_meta)
    if not episodes:
        return
    indices = np.unique(np.concatenate(list(episodes.values())))
    train = loaders.train
    subset = DataLoader(
        Subset(train.dataset, indices.tolist()),
        batch_size=train.batch_size,
        num_workers=train.num_workers,
        pin_memory=train.pin_memory,
    )
    device = torch.device(cfg.runtime.device)
    x_train, y_train = embed_split(model, subset, device, verbose=True, split="train")
    if not np.array_equal(y_train, train_labels[indices]):
        raise ValueError(
            f"{common_meta['dataset']}: split_labels disagrees with the training loader's labels"
        )
    x_test, y_test = embed_split(model, loaders.test, device, verbose=True, split="test")
    local_episodes = {key: np.searchsorted(indices, ep) for key, ep in episodes.items()}
    meta: ResultMetadata = {**common_meta, "feature_dim": x_train.shape[1], "n_test": len(x_test)}
    for row in evaluate_few_shot(
        FeatureSplit(x_train, y_train),
        FeatureSplit(x_test, y_test),
        local_episodes,
        cfg,
        plan,
        meta,
        strict=strict,
    ):
        yield "few_shot", [row]


def evaluate_resample(
    splits: FeatureSplits[np.ndarray],
    cfg: RunConfig,
    plan: DatasetRunPlan,
    common_meta: ResultMetadata,
    *,
    strict: bool = False,
) -> list[dict[str, Any]]:
    """Refit the linear probe on stratified bootstrap resamples of unstandardized ``splits``.

    Each seed in ``resample.seeds`` replaces the training split with its resample, drawn by
    ``stratified_bootstrap_indices``, and runs the linear probe as ``linear`` does, with the same
    validation split; ``feature_standardize`` uses the resample's own statistics. Returns one row
    per seed and the ``<metric>_mean`` and ``<metric>_std`` rows (sample standard deviation over
    seeds), or no rows when a seed finds no usable C.
    """
    if plan.skip_resample:
        return []
    meta: ResultMetadata = {**common_meta, "config_hash": plan.resample_hash}
    method = cfg.classification.resample_method
    labels = splits.train.labels
    rows: list[dict[str, Any]] = []
    for seed in cfg.classification.resample.seeds:
        draw = stratified_bootstrap_indices(labels, seed, common_meta["num_classes"])
        resample = replace(splits, train=FeatureSplit(splits.train.features[draw], labels[draw]))
        if cfg.classification.feature_standardize:
            resample = standardize_features(resample)
        try:
            fields = _linear_probe_fields(resample, _c_values(cfg), cfg)
        except LinearProbeDivergedError as exc:  # allow-except: Other metrics remain usable.
            if strict:
                raise
            logger.warning(
                "[resample] dataset=%s: skipping every seed, seed %s found no usable C: %s",
                common_meta["dataset"],
                seed,
                exc,
            )
            return []
        rows.append(
            ResampleResult(
                **meta, method=method, metric_name=plan.metric_name, resample_seed=seed, **fields
            ).to_row()
        )
    values = np.array([row["metric_value"] for row in rows])
    summary = {"mean": values.mean(), "std": values.std(ddof=1)}
    rows.extend(
        EvaluationResult(
            **meta,
            method=method,
            metric_name=f"{plan.metric_name}_{stat}",
            metric_value=float(value),
        ).to_row()
        for stat, value in summary.items()
    )
    return rows


def _training_subset_rows(
    splits: FeatureSplits[np.ndarray],
    cfg: RunConfig,
    plan: DatasetRunPlan,
    common_meta: ResultMetadata,
    *,
    strict: bool = False,
) -> Iterator[tuple[OutputKind, list[dict[str, Any]]]]:
    """Yield few-shot rows one episode at a time, then all resample rows, from raw ``splits``."""
    episodes = plan_few_shot_episodes(splits.train.labels, plan, common_meta)
    for row in evaluate_few_shot(
        splits.train, splits.test, episodes, cfg, plan, common_meta, strict=strict
    ):
        yield "few_shot", [row]
    resample_rows = evaluate_resample(splits, cfg, plan, common_meta, strict=strict)
    if resample_rows:
        yield "resample", resample_rows


def run_classification(  # noqa: PLR0913 - keep the CLI failure policy explicit
    cfg: RunConfig,
    plan: DatasetRunPlan,
    model: BenchModel,
    loaders: LoaderSplits[DataLoader[Any]],
    common_meta: ResultMetadata,
    *,
    strict: bool = False,
) -> Iterator[tuple[OutputKind, list[dict[str, Any]]]]:
    """Yield each completed measurement's output kind and rows for immediate persistence."""
    train_loader, val_loader, test_loader = loaders.train, loaders.val, loaders.test
    device = torch.device(cfg.runtime.device)
    metric_name = plan.metric_name
    x_train, y_train = embed_split(model, train_loader, device, verbose=True, split="train")
    x_val, y_val = embed_split(model, val_loader, device, verbose=True, split="val")
    x_test, y_test = embed_split(model, test_loader, device, verbose=True, split="test")

    splits = FeatureSplits(
        FeatureSplit(x_train, y_train), FeatureSplit(x_val, y_val), FeatureSplit(x_test, y_test)
    )
    raw_splits = splits
    if cfg.classification.feature_standardize:
        splits = standardize_features(splits)
    common_meta = {
        **common_meta,
        "feature_dim": x_train.shape[1],
        "n_train": len(x_train),
        "n_val": len(x_val),
        "n_test": len(x_test),
    }

    if not plan.skip_knn:
        knn_device = cfg.classification.knn_device or cfg.runtime.device
        knn_score, knn_lo, knn_hi, knn_cal, knn_n_bins = evaluate_knn(
            splits.train, splits.test, cfg, device=knn_device, n_neighbors=cfg.classification.knn_k
        )
        row = EvaluationResult(
            **common_meta,
            method=cfg.classification.knn_method,
            metric_name=metric_name,
            metric_value=knn_score,
            ci_lower=knn_lo,
            ci_upper=knn_hi,
            ece=knn_cal["ece"],
            rms_ce=knn_cal["rms_ce"],
            mce=knn_cal["mce"],
            calibration_n_bins=knn_n_bins,
        ).to_row()
        yield "models", [row]

    if not plan.skip_linear:
        try:
            linear_fields = _linear_probe_fields(splits, _c_values(cfg), cfg)
        except LinearProbeDivergedError as exc:  # allow-except: Other metrics remain usable.
            if strict:
                raise
            logger.warning(
                "[linear] model=%s dataset=%s bands=%s norm=%s: skipping, no usable C found. Diagnostic: %s",
                common_meta.get("model"),
                common_meta.get("dataset"),
                common_meta.get("bands"),
                common_meta.get("normalization"),
                exc,
            )
        else:
            row = EvaluationResult(
                **common_meta,
                method=cfg.classification.linear_method,
                metric_name=metric_name,
                **linear_fields,
            ).to_row()
            yield "models", [row]
    yield from _training_subset_rows(raw_splits, cfg, plan, common_meta, strict=strict)
    if not plan.skip_id:
        id_rows = evaluate_intrinsic_dim(
            {"train": x_train, "val": x_val, "test": x_test},
            cfg,
            common_meta,
            only_metrics=plan.id_missing_metrics if cfg.output.resume else None,
        )
        yield "intrinsic_dim", id_rows

    if not plan.skip_profile:
        profile_rows = evaluate_profile(model, train_loader, cfg, common_meta)
        yield "profiles", profile_rows


def instantiate_dataset_model(
    cfg: RunConfig,
    model_cfg: ModelPreset,
    bench: BenchDataset,
    train_dataset: Dataset[Any],
    device: torch.device,
) -> BenchModel:
    """Construct the model with bands matching the loaded tensor channels."""
    first = train_dataset[0]
    sample = first["image"]
    bands_list = bench.resolve_band_specs(cfg.input.bands)
    if len(bands_list) != sample.shape[-3]:
        raise ValueError(
            f"BandSpec count {len(bands_list)} != tensor channel count {sample.shape[-3]} "
            f"for dataset {bench.name}; sample-level canonicalization may have changed shape."
        )

    instantiate_kwargs: dict[str, Any] = {
        "bands": bands_list,
        "normalization": NORMALIZATIONS[cfg.input.normalization],
    }
    if model_cfg.kwargs.get("mode") == "empirical":
        # Empirical RCF whitens against real patches, so it needs the dataset.
        instantiate_kwargs["dataset"] = train_dataset
    model: BenchModel = build_model(
        model_cfg,
        native_image_size=sample.shape[-1],
        resized_from=first.get("resized_from"),
        **instantiate_kwargs,
    )
    model.to(device).eval()
    return model


def dataset_metadata(
    cfg: RunConfig,
    ds_name: str,
    ds_cls: type[BenchDataset],
    model_cfg: ModelPreset,
    config_hash: str,
) -> ResultMetadata:
    """Collect result metadata before loading data or initializing the model."""
    linear = cfg.classification.linear
    return {
        "dataset": ds_name,
        "seed": cfg.runtime.seed,
        "model": model_cfg.target,
        "name": model_cfg.name,
        "normalization": recorded_normalization(model_cfg, NORMALIZATIONS[cfg.input.normalization]),
        "image_size": cfg.input.image_size,
        "interpolation": cfg.input.interpolation,
        "partition": cfg.input.partition,
        "bands": normalize_bands_value(cfg.input.bands),
        "num_classes": ds_cls.num_classes,
        "config_hash": config_hash,
        "c_range_start": linear.c_log10_start,
        "c_range_stop": linear.c_log10_stop,
        "c_range_num": linear.c_count,
        "merge_val": linear.refit_train_val,
        "bootstrap": cfg.classification.bootstrap_samples,
        "res": model_cfg.kwargs.get("res"),
        "pool": model_cfg.kwargs.get("pool"),
    }


def _cache_segmentation_loaders(
    cfg: RunConfig, ds_name: str, loaders: LoaderSplits[DataLoader[Any]]
) -> "LoaderSplits[BatchLoader]":
    """Serve segmentation splits from ``runtime.sample_cache``; ``none`` keeps the loaders."""
    mode = cfg.runtime.sample_cache
    if mode == "none":
        return LoaderSplits(loaders.train, loaders.val, loaders.test)
    from geo_eval_harness.datasets.sample_cache import cache_loader

    num_classes = get_bench_dataset_class(ds_name).num_classes

    def cached(loader: DataLoader[Any], split: str) -> "BatchLoader":
        identity: dict[str, object] = {
            "dataset": ds_name,
            "num_classes": num_classes,
            "split": split,
            "partition": cfg.input.partition if split == "train" else "default",
            "bands": normalize_bands_value(cfg.input.bands),
            "image_size": cfg.input.image_size,
            "interpolation": cfg.input.interpolation,
            "time_steps": cfg.input.time_steps,
        }
        return cache_loader(
            loader,
            mode=mode,
            identity=identity,
            cache_dir=Path(cfg.runtime.sample_cache_dir),
            device=torch.device(cfg.runtime.device),
            num_workers=cfg.runtime.workers,
        )

    return LoaderSplits(
        cached(loaders.train, "train"), cached(loaders.val, "val"), cached(loaders.test, "test")
    )


def run_dataset(
    cfg: RunConfig,
    ds_name: str,
    completed: ResumeState,
    *,
    strict: bool = False,
) -> Iterator[tuple[OutputKind, list[dict[str, Any]]]]:
    """Load and evaluate one dataset unless resume marks it complete."""
    ds_cls = get_bench_dataset_class(ds_name)

    cfg, model_cfg = resolve_run_config(cfg, ds_name)
    config_hash = resume_config_hash(cfg, model_cfg, task=ds_cls.task)
    common_meta = dataset_metadata(cfg, ds_name, ds_cls, model_cfg, config_hash)
    few_shot_hash = few_shot_config_hash(cfg, model_cfg, task=ds_cls.task)
    resample_hash = resample_config_hash(cfg, model_cfg, task=ds_cls.task)
    plan = plan_dataset_run(
        cfg,
        ds_cls,
        common_meta,
        completed,
        few_shot_hash=few_shot_hash,
        resample_hash=resample_hash,
    )
    if plan.skip_dataset:
        logger.info("[%s] Resume preflight: all requested work already complete", ds_name)
        return

    torch.manual_seed(cfg.runtime.seed)
    train_dataset, train_loader, val_loader, test_loader = get_datasets(
        dataset_name=ds_name,
        partition_name=cfg.input.partition,
        batch_size=cfg.runtime.batch_size,
        num_workers=cfg.runtime.workers,
        return_val=True,
        image_size=cfg.input.image_size,
        interpolation=cfg.input.interpolation,
        bands=cfg.input.bands,
        time_steps=cfg.input.time_steps,
        # A fixed training order makes few-shot episodes and resamples identical across models.
        shuffle_train=ds_cls.task == "segmentation",
    )

    bench = ds_cls()
    model = instantiate_dataset_model(
        cfg, model_cfg, bench, train_dataset, torch.device(cfg.runtime.device)
    )
    common_meta["normalization"] = model.effective_normalization
    loaders = LoaderSplits(train_loader, val_loader, test_loader)
    if ds_cls.task == "segmentation":
        seg_loaders = _cache_segmentation_loaders(cfg, ds_name, loaders)
        for rows in run_segmentation(cfg, model, seg_loaders, common_meta):
            yield "models", rows
        return
    if plan.only_few_shot:
        train_labels = bench.split_labels(train_dataset)
        if train_labels is not None:
            yield from run_few_shot_on_episode_samples(
                cfg, plan, model, loaders, train_labels, common_meta, strict=strict
            )
            return
    for kind, rows in run_classification(cfg, plan, model, loaders, common_meta, strict=strict):
        if cfg.output.resume and kind in ("intrinsic_dim", "profiles"):
            rows = filter_completed_metric_rows(rows, completed.completed_metrics, KEY_COLS)
        yield kind, rows


def load_completed_outputs(cfg: RunConfig, output_paths: Mapping[OutputKind, str]) -> ResumeState:
    """Read each distinct output once, merging side files only into metric resume keys."""
    completed = ResumeState(set(), {})
    if cfg.output.resume:
        for path in set(output_paths.values()):
            if not os.path.exists(path):
                continue
            runs, metrics = load_completed(path)
            if path == output_paths["models"]:
                completed.completed_runs.update(runs)
            if path == output_paths["few_shot"]:
                completed.completed_few_shot.update(load_completed(path, FEW_SHOT_KEY_COLS)[0])
            for metric_name, keys in metrics.items():
                completed.completed_metrics.setdefault(metric_name, set()).update(keys)
            logger.info("Resume mode: Found %d existing results in %s", len(runs), path)

    return completed


def main(cfg: RunConfig, *, strict: bool = False) -> None:
    """Run the benchmark pipeline for all configured datasets and models."""
    device = str(resolve_device(cfg.runtime.device))
    cfg = cfg.model_copy(update={"runtime": cfg.runtime.model_copy(update={"device": device})})
    torch.set_float32_matmul_precision(cfg.runtime.matmul_precision)
    dataset_names = list_datasets() if cfg.datasets == ["all"] else cfg.datasets

    # An explicit output.file takes every kind of row; otherwise each kind has its own directory.
    name = load_model_preset(cfg.model, seed=cfg.runtime.seed).name
    output_paths: dict[OutputKind, str] = {
        kind: resolve_output_path(
            cfg.output.directory, cfg.output.file, model_results_path(kind, name)
        )
        for kind in ("models", "profiles", "intrinsic_dim", "few_shot", "resample")
    }
    distinct_paths = sorted(set(output_paths.values()))
    for path in distinct_paths:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    completed = load_completed_outputs(cfg, output_paths)
    for ds_name in tqdm(dataset_names, desc="Datasets"):
        for kind, rows in run_dataset(cfg, ds_name, completed, strict=strict):
            append_rows_atomic(output_paths[kind], rows)

    logger.info("Benchmark complete. Results appended to %s", ", ".join(distinct_paths))
