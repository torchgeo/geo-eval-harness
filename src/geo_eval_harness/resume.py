"""Resume keys and plans for unfinished benchmark work."""

import hashlib
import json
import logging
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import pandas as pd
import torch

from geo_eval_harness.config.presets import ModelPreset
from geo_eval_harness.config.run import FeatureProfileConfig, IntrinsicDimensionConfig, RunConfig
from geo_eval_harness.config.schema import Adaptation, ClassificationConfig, SegmentationConfig
from geo_eval_harness.devices import gpu_name
from geo_eval_harness.intrinsic_dim import FEATURE_SPECTRUM_METRICS

if TYPE_CHECKING:
    from geo_eval_harness.datasets.base import BenchDataset

logger = logging.getLogger(__name__)

KEY_COLS = (
    "dataset",
    "method",
    "model",
    "name",
    "normalization",
    "image_size",
    "interpolation",
    "partition",
    "bands",
    "num_classes",
    # Dataset overrides can change resolution or pooling under one model name (Scale-MAE).
    "res",
    "pool",
    # Include result-affecting settings not represented by the other columns.
    "config_hash",
)

#: Extra key columns of few-shot rows.
EPISODE_COLS = ("shots", "episode_seed")
FEW_SHOT_KEY_COLS = (*KEY_COLS, *EPISODE_COLS)

_LORA_FIELDS = {
    "lora_rank",
    "lora_target_modules",
    "lora_alpha",
    "lora_last_blocks",
    "backbone_learning_rate",
}

_UNHASHED_ADAPTATION_FIELDS = {
    Adaptation.FROZEN: _LORA_FIELDS | {"full_finetune"},
    Adaptation.LORA: {"full_finetune"},
    Adaptation.FULL: _LORA_FIELDS - {"backbone_learning_rate"},
}

#: Segmentation options hashed only when set (truthy), so rows stored without them still match.
_OPTIONAL_SEGMENTATION_FIELDS = (
    "weight_decay",
    "head_dropout",
    "early_stopping_patience",
    "lora_last_blocks",
    "feature_standardize",
    "gradient_checkpointing",
)


def resume_config_hash(config: RunConfig, model_cfg: ModelPreset, *, task: str) -> str:
    """Fingerprint result-affecting settings for one resolved image run.

    Excludes the model and KNN devices and worker count, which only control execution, and the
    probe selection (``methods``, ``few_shot``); few-shot rows use :func:`few_shot_config_hash`.
    Includes batch size because it can change floating-point results. LoRA settings count only when
    ``lora_rank`` enables LoRA, so preset LoRA targets do not change frozen-probe hashes.
    ``neck``, ``upsampler``,
    ``weight_decay``, ``head_dropout``, ``lora_last_blocks``, ``full_finetune`` (with its
    ``backbone_learning_rate``), ``early_stopping_patience``, ``feature_standardize`` (both tasks),
    ``gradient_checkpointing`` and the probe sweep count only when set, ``amp`` only when not
    ``fp16``, ``runtime.matmul_precision`` only when not ``highest``, and ``neck_norm`` only when
    a neck uses it, so a run that leaves them unset matches rows stored without them.
    ``task`` comes from the resolved dataset class. Only segmentation hashes cover the
    ``segmentation`` section and the best-validation model-selection protocol, so segmentation
    settings such as a preset's ``segmentation.layers`` never change the hash of classification,
    profile, or intrinsic-dimension rows. Segmentation hashes also cover ``classification``.
    """
    classification_exclude = {"methods", "few_shot"}
    if not config.classification.feature_standardize:
        classification_exclude.add("feature_standardize")
    runtime_fields = {"seed", "batch_size"}
    if config.runtime.matmul_precision != "highest":
        runtime_fields.add("matmul_precision")
    payload = {
        "schema_version": config.schema_version,
        "model": {
            "name": model_cfg.name,
            "target": _canonical_key_cell(model_cfg.target),
            "kwargs": model_cfg.kwargs,
        },
        "input": config.input.model_dump(mode="json"),
        "classification": config.classification.model_dump(
            mode="json", exclude=classification_exclude
        ),
        "runtime": config.runtime.model_dump(mode="json", include=runtime_fields),
    }
    # Stored hashes include a null KNN device, so the key stays in the payload.
    payload["classification"]["knn_device"] = None
    if task == "segmentation":
        segmentation = config.segmentation
        payload["segmentation"] = segmentation.model_dump(
            mode="json", exclude=_unset_segmentation_fields(segmentation)
        ) | {"selection_protocol": "best-validation-miou"}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode()).hexdigest()[:16]


def few_shot_config_hash(config: RunConfig, model_cfg: ModelPreset, *, task: str) -> str:
    """Fingerprint few-shot rows like :func:`resume_config_hash`, minus settings they never use.

    ``knn_k``, ``calibration.n_bins_knn``, ``linear.refit_train_val``, and
    ``calibration.temp_scale`` are fixed; ``few_shot.c`` counts only when it is not the default.
    """
    classification = config.classification
    defaults = ClassificationConfig()
    as_run = classification.model_copy(
        update={
            "knn_k": defaults.knn_k,
            "linear": classification.linear.model_copy(update={"refit_train_val": False}),
            "calibration": classification.calibration.model_copy(
                update={"temp_scale": False, "n_bins_knn": defaults.calibration.n_bins_knn}
            ),
        }
    )
    base = resume_config_hash(
        config.model_copy(update={"classification": as_run}), model_cfg, task=task
    )
    if classification.few_shot.c == defaults.few_shot.c:
        return base
    encoded = json.dumps({"config_hash": base, "few_shot_c": classification.few_shot.c})
    return hashlib.sha256(encoded.encode()).hexdigest()[:16]


def _intrinsic_dim_hash(base: str, id_cfg: IntrinsicDimensionConfig) -> str:
    """Extend ``base`` when ``max_samples`` differs from the default."""
    if id_cfg.max_samples == IntrinsicDimensionConfig().max_samples:
        return base
    encoded = json.dumps({"config_hash": base, "max_samples": id_cfg.max_samples}, sort_keys=True)
    return hashlib.sha256(encoded.encode()).hexdigest()[:16]


def intrinsic_dim_config_hash(config: RunConfig, model_cfg: ModelPreset, *, task: str) -> str:
    """Fingerprint intrinsic-dimension rows, hashing ``max_samples`` when non-default."""
    base = resume_config_hash(config, model_cfg, task=task)
    return _intrinsic_dim_hash(base, config.intrinsic_dim)


def _profile_hardware(device_str: str) -> dict[str, str]:
    """Return hardware identity for profile resume without requiring a live GPU in unit tests."""
    if device_str == "auto":
        return {"device_type": "auto", "gpu_name": ""}
    device = torch.device(device_str)
    has_gpu = (device.type == "cuda" and torch.cuda.is_available()) or (
        device.type == "mps" and torch.backends.mps.is_available()
    )
    hardware = gpu_name(device) if has_gpu else ""
    return {"device_type": device.type, "gpu_name": hardware}


def _profile_hash(base: str, config: RunConfig) -> str:
    """Bind profile resume keys to base settings, hardware, and timing parameters."""
    profile = config.profile
    payload: dict[str, Any] = {
        "config_hash": base,
        "hardware": _profile_hardware(config.runtime.device),
        "n_warmup": profile.n_warmup,
        "n_measure": profile.n_measure,
    }
    if profile.cpu_throughput.enabled:
        payload["cpu_throughput"] = profile.cpu_throughput.model_dump(
            mode="json", exclude={"enabled"}
        )
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()[:16]


def profile_config_hash(config: RunConfig, model_cfg: ModelPreset, *, task: str) -> str:
    """Fingerprint profile rows with hardware and timing settings."""
    base = resume_config_hash(config, model_cfg, task=task)
    return _profile_hash(base, config)


def _unset_segmentation_fields(segmentation: SegmentationConfig) -> set[str]:
    """Return segmentation fields left out of the resume hash because they are unset."""
    segmentation_exclude = set(_UNHASHED_ADAPTATION_FIELDS[segmentation.adaptation])
    if segmentation.neck == "none":
        segmentation_exclude.add("neck")
    if segmentation.neck == "none" or segmentation.neck_norm == "none":
        segmentation_exclude.add("neck_norm")
    if segmentation.upsampler == "none":
        segmentation_exclude.add("upsampler")
    if segmentation.amp == "fp16":
        segmentation_exclude.add("amp")
    segmentation_exclude.update(
        name for name in _OPTIONAL_SEGMENTATION_FIELDS if not getattr(segmentation, name)
    )
    if not segmentation.sweep_learning_rates:
        segmentation_exclude.update({"sweep_learning_rates", "sweep_weight_decays"})
    return segmentation_exclude


def normalize_bands_value(bands: Iterable[object] | None) -> str:
    """Convert a band selection to a stable string for logs, CSVs, and resume keys.

    Accept ``"rgb"``/``"all"``, explicit lists, or ``None``.
    Lists become comma-separated names; ``None`` becomes ``"all"``.
    """
    if bands is None:
        return "all"
    if isinstance(bands, str):
        return bands
    return ",".join(str(b) for b in bands)


def _canonical_key_cell(value: object) -> str:
    """Normalize a resume-key cell so config and CSV values compare equally.

    Pandas may read ``224`` as ``224.0`` when a CSV column has missing values.
    Convert whole-number floats to integers for comparison; leave non-numeric values unchanged.
    """
    if value is None:
        return ""
    s = str(value).strip()
    if not s:
        return ""
    # Stored hashes and result keys use this stable namespace across package renames.
    if s.startswith("geo_eval_harness."):
        return "torchgeo_bench." + s.removeprefix("geo_eval_harness.")
    try:
        f = float(s)
    except ValueError:  # allow-except: resume keys contain both text and numeric CSV cells
        return s
    return str(int(f)) if f.is_integer() else s


def _completed_run_keys(
    existing_df: pd.DataFrame,
    key_cols: Sequence[str],
    metric_name: str | None = None,
) -> set[tuple[str, ...]]:
    """Build resume keys from existing rows, optionally requiring a metric."""
    df = existing_df
    if metric_name is not None:
        if "metric_name" not in df.columns:
            return set()
        df = df[df["metric_name"].fillna("").astype(str) == metric_name]
    rows = df[list(key_cols)].fillna("").to_numpy()
    return {tuple(_canonical_key_cell(cell) for cell in row) for row in rows}


def _row_key(row: dict[str, Any], key_cols: Sequence[str]) -> tuple[str, ...]:
    return tuple(_canonical_key_cell(row.get(col, "")) for col in key_cols)


def filter_completed_metric_rows(
    rows: list[dict[str, Any]],
    completed_metrics: dict[str, set[tuple[str, ...]]],
    key_cols: Sequence[str],
) -> list[dict[str, Any]]:
    """Drop rows whose (metric_name, resume-key) already exists in the output CSV."""
    filtered: list[dict[str, Any]] = []
    for row in rows:
        metric_name = str(row.get("metric_name", ""))
        key = _row_key(row, key_cols)
        if key in completed_metrics.get(metric_name, set()):
            continue
        filtered.append(row)
    return filtered


def _profile_has_gpu_memory(device_str: str) -> bool:
    """Return whether ``profile_inference`` reports GPU memory metrics on ``device_str``."""
    if device_str.startswith("cuda"):
        return True
    if device_str.startswith("mps"):
        match = re.match(r"(\d+)\.(\d+)", torch.__version__)
        return match is not None and (int(match.group(1)), int(match.group(2))) >= (2, 13)
    return False


def _profile_metric_names(
    profile_cfg: FeatureProfileConfig | None, device_str: str = "cpu"
) -> list[str]:
    """Return the required profile metrics for resume completeness checks."""
    names = [
        "throughput_samples_per_sec",
        "latency_ms_per_batch_p50",
        "params_m",
        "gflops",
    ]
    if _profile_has_gpu_memory(device_str):
        names.extend(["peak_gpu_mem_gb", "reserved_gpu_mem_gb"])
    if profile_cfg is not None and profile_cfg.cpu_throughput.enabled:
        names.extend(["throughput_samples_per_sec_cpu", "latency_ms_per_batch_p50_cpu"])
    return names


def load_completed(
    output_path: str, key_cols: Sequence[str] = KEY_COLS
) -> tuple[set[tuple[str, ...]], dict[str, set[tuple[str, ...]]]]:
    """Read an existing results CSV into resume-key sets (overall and per-metric)."""
    existing_df = pd.read_csv(output_path, dtype={"config_hash": str})
    for col in key_cols:
        if col not in existing_df.columns:
            existing_df[col] = ""
    completed_runs = _completed_run_keys(existing_df, key_cols)
    completed_metrics: dict[str, set[tuple[str, ...]]] = {}
    if "metric_name" in existing_df.columns:
        completed_metrics = {
            str(metric): _completed_run_keys(existing_df, key_cols, str(metric))
            for metric in existing_df["metric_name"].dropna().unique()
        }
    return completed_runs, completed_metrics


@dataclass
class ResumeState:
    """Completed result keys and per-metric keys from earlier runs."""

    completed_runs: set[tuple[str, ...]]
    completed_metrics: dict[str, set[tuple[str, ...]]]
    completed_few_shot: set[tuple[str, ...]] = field(default_factory=set)


@dataclass(frozen=True)
class DatasetRunPlan:
    """Resume-aware execution plan for one dataset/config combination."""

    metric_name: str
    skip_dataset: bool
    skip_knn: bool
    skip_linear: bool
    skip_id: bool
    skip_profile: bool
    id_missing_metrics: frozenset[str] = frozenset()
    few_shot_episodes: frozenset[tuple[int, int]] = frozenset()
    few_shot_hash: str = ""
    id_hash: str = ""
    profile_hash: str = ""

    @property
    def only_few_shot(self) -> bool:
        """Whether few-shot episodes are the only pending work."""
        return bool(self.few_shot_episodes) and all(
            (self.skip_knn, self.skip_linear, self.skip_id, self.skip_profile)
        )


def plan_dataset_run(
    cfg: RunConfig,
    ds_cls: "type[BenchDataset]",
    common_meta: Mapping[str, object],
    completed: ResumeState,
    *,
    few_shot_hash: str | None = None,
) -> DatasetRunPlan:
    """Plan which work remains for a dataset before loading data or a model."""
    ds_name = common_meta["dataset"]
    model_key = (*(_canonical_key_cell(common_meta[key]) for key in KEY_COLS[2:]),)
    completed_runs, completed_metrics = completed.completed_runs, completed.completed_metrics

    if ds_cls.task == "segmentation":
        seg_key = (ds_name, cfg.segmentation.method, *model_key)
        if cfg.output.per_class_iou:
            required = ("mIoU", *(f"IoU_class_{index}" for index in range(ds_cls.num_classes)))
            done = all(seg_key in completed_metrics.get(metric, set()) for metric in required)
        else:
            done = seg_key in completed_runs
        return DatasetRunPlan(
            metric_name="mIoU",
            skip_dataset=bool(cfg.output.resume and done),
            skip_knn=True,
            skip_linear=True,
            skip_id=True,
            skip_profile=True,
        )

    knn_key = (ds_name, cfg.classification.knn_method, *model_key)
    linear_key = (ds_name, cfg.classification.linear_method, *model_key)
    base_hash = str(common_meta["config_hash"])
    id_hash = _intrinsic_dim_hash(base_hash, cfg.intrinsic_dim) if cfg.intrinsic_dim.enabled else ""
    profile_hash = _profile_hash(base_hash, cfg) if cfg.profile.enabled else ""
    id_key = _row_key({**common_meta, "method": "intrinsic_dim", "config_hash": id_hash}, KEY_COLS)
    profile_key = _row_key(
        {**common_meta, "method": "profile", "config_hash": profile_hash}, KEY_COLS
    )

    skip_knn = bool(
        "knn" not in cfg.classification.methods or (cfg.output.resume and knn_key in completed_runs)
    )
    skip_linear = bool(
        (cfg.output.resume and linear_key in completed_runs)
        or "linear" not in cfg.classification.methods
    )
    few_shot_hash = str(common_meta["config_hash"]) if few_shot_hash is None else few_shot_hash
    few_shot_meta = {**common_meta, "config_hash": few_shot_hash}
    few_shot_episodes = _missing_few_shot_episodes(
        cfg, ds_cls, few_shot_meta, completed.completed_few_shot
    )

    id_cfg = cfg.intrinsic_dim
    id_enabled = id_cfg.enabled
    id_metric_names = []
    if id_enabled:
        for split in id_cfg.splits:
            id_metric_names.extend(f"id_{est}_{split}" for est in id_cfg.estimators)
            id_metric_names.extend(
                f"spectrum_{metric}_{split}" for metric in FEATURE_SPECTRUM_METRICS
            )
    # Track individual metrics so missing spectrum rows do not force expensive estimators to rerun.
    id_missing_metrics = frozenset(
        metric
        for metric in id_metric_names
        if not (cfg.output.resume and id_key in completed_metrics.get(metric, set()))
    )
    skip_id = (not id_enabled) or bool(id_metric_names and not id_missing_metrics)

    profile_cfg = cfg.profile
    profile_enabled = profile_cfg.enabled
    profile_metric_names = (
        _profile_metric_names(profile_cfg, cfg.runtime.device) if profile_enabled else []
    )
    skip_profile = (not profile_enabled) or bool(
        cfg.output.resume
        and profile_metric_names
        and all(
            profile_key in completed_metrics.get(metric, set()) for metric in profile_metric_names
        )
    )

    return DatasetRunPlan(
        metric_name="micro_mAP" if ds_cls.multilabel else "accuracy",
        skip_dataset=(
            skip_knn and skip_linear and not few_shot_episodes and skip_id and skip_profile
        ),
        skip_knn=skip_knn,
        skip_linear=skip_linear,
        skip_id=skip_id,
        skip_profile=skip_profile,
        id_missing_metrics=id_missing_metrics,
        few_shot_episodes=few_shot_episodes,
        few_shot_hash=few_shot_hash,
        id_hash=id_hash,
        profile_hash=profile_hash,
    )


def _missing_few_shot_episodes(
    cfg: RunConfig,
    ds_cls: "type[BenchDataset]",
    common_meta: Mapping[str, object],
    completed_few_shot: set[tuple[str, ...]],
) -> frozenset[tuple[int, int]]:
    """Return the requested ``(shots, episode_seed)`` pairs that have no few-shot row yet."""
    classification = cfg.classification
    if "few_shot" not in classification.methods:
        return frozenset()
    if ds_cls.multilabel:
        logger.warning(
            "[%s] Skipping few-shot probes: they support single-label datasets only.",
            common_meta["dataset"],
        )
        return frozenset()
    meta = {**common_meta, "method": classification.few_shot_method}
    requested = (
        (shots, episode)
        for shots in classification.few_shot.shots
        for episode in range(classification.few_shot.episodes)
    )
    return frozenset(
        (shots, episode)
        for shots, episode in requested
        if not (
            cfg.output.resume
            and _row_key(meta | {"shots": shots, "episode_seed": episode}, FEW_SHOT_KEY_COLS)
            in completed_few_shot
        )
    )
