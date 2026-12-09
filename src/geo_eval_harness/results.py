"""Result rows, bootstrap CIs, atomic CSV writing, and per-model storage.

``EvaluationResult`` defines the CSV columns used by ``scripts/`` and ``experiments/``.
Its field order is the header of every committed ``results/models/*.csv``; adding a column
requires rewriting those headers to match.

Metrics go to ``results/models/<model name>.csv``, so rerunning a model touches only its own file.

Profiles go to ``results/profiles/<model name>.csv``.
Intrinsic-dimension results go to ``results/intrinsic_dim/<model name>.csv``.
Few-shot probe rows (:class:`FewShotResult`) go to ``results/few_shot/<model name>.csv``.
Time-series segmentation rows (:class:`TemporalResult`) go to ``results/temporal/<model name>.csv``
through :func:`write_temporal_result`, which also stores each row's pooled test confusion matrix and
per-sample mIoUs in an ``.npz`` sidecar (:func:`temporal_sidecar_path`). Time-series regression
rows go to the same file through :func:`write_temporal_regression_result`, whose sidecars hold
per-sample RMSEs instead of a confusion matrix.
Routine metric runs leave these files untouched.
:func:`load_results` combines a directory into one DataFrame.
"""

import hashlib
import io
import json
import logging
import math
import os
import re
import stat
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, cast

import numpy as np
import pandas as pd
import torch

from geo_eval_harness.config.schema import Adaptation, SegmentationConfig, TemporalConfig
from geo_eval_harness.devices import float64_device
from geo_eval_harness.resume import EPISODE_COLS, KEY_COLS, _canonical_key_cell

logger = logging.getLogger(__name__)

DEFAULT_RESULTS_DIR = "results/models"

# The resume key minus ``config_hash`` (an unhashed row and a hashed rerun of
# the same measurement share a key, so the hashed row replaces the unhashed
# one), plus ``metric_name`` (one run emits several metric rows under
# the same resume key) and ``seed`` (absent from the resume key, but different
# seeds are different measurements -- without it a multi-seed sweep would
# collapse to a single arbitrary seed).
_BASE_DEDUP_KEY_COLS = (*(c for c in KEY_COLS if c != "config_hash"), "metric_name", "seed")

#: Segmentation setup columns. They describe the training setup of a row and join
#: :data:`DEDUP_KEY_COLS` (not the resume key, which keeps ``config_hash``). Every cell
#: is CSV text from :func:`format_setup_value`; empty means "does not apply".
SETUP_COLS = (
    "adaptation",
    "decoder",
    "neck",
    "upsampler",
    "epochs",
    "head_lr",
    "backbone_lr",
    "weight_decay",
    "head_dropout",
    "lora_rank",
    "lora_alpha",
    "lora_last_blocks",
    "class_weights",
    "selection_metric",
    "early_stopping_patience",
)

#: Setup columns compared as numbers, so ``1e-3`` and ``0.001`` give the same key.
#: Other columns keep the generic comparison (hex config hashes can parse as floats).
NUMERIC_SETUP_COLS = frozenset(
    {
        "epochs",
        "head_lr",
        "backbone_lr",
        "weight_decay",
        "head_dropout",
        "lora_rank",
        "lora_alpha",
        "lora_last_blocks",
    }
)

#: ``selection_metric`` cell of segmentation rows: the epoch with the best validation mIoU
#: is restored. The ``config_hash`` payload names the same protocol ``best-validation-miou``.
SELECTION_METRIC = "val_miou"

DEDUP_KEY_COLS = (*_BASE_DEDUP_KEY_COLS, *EPISODE_COLS, *SETUP_COLS)

#: Temporal axes of :class:`TemporalResult`; they extend the dedup key of temporal rows.
TEMPORAL_COLS = (
    "input_config",
    "temporal_steps",
    "cloud_mask",
    "encoder_mode",
    "aggregator",
    "positional_encoding",
    "decoder_widths",
    "label_ratio",
    "train_steps",
)

#: Dedup key of temporal rows. Rows without the temporal columns key them as empty.
TEMPORAL_DEDUP_KEY_COLS = (*DEDUP_KEY_COLS, *TEMPORAL_COLS)

_NUMERIC_KEY_COLS = NUMERIC_SETUP_COLS | {"temporal_steps", "label_ratio", "train_steps"}
#: Temporal columns that join a row's sidecar id only when set, so rows without a step budget
#: keep the sidecar ids they were stored under.
_SET_ONLY_ID_COLS = frozenset({"train_steps"})
_OPTIONAL_KEY_COLS = (*EPISODE_COLS, *SETUP_COLS, *TEMPORAL_COLS)

_UNSAFE = re.compile(r"[^A-Za-z0-9_.-]+")


def format_setup_value(value: object) -> str | None:
    """Return the CSV text of a setup or result cell, or ``None`` (empty) when unset.

    Whole numbers are written as integers (``20``, ``16`` for ``16.0``, ``0``); other floats
    use their shortest round-trip ``repr`` (``0.001``, ``1e-05``). Strings pass through.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        raise TypeError("setup columns hold tokens, not booleans")
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isfinite(value) and value.is_integer():
            return str(int(value))
        return repr(value)
    return str(value)


def segmentation_setup_columns(seg: SegmentationConfig) -> dict[str, str | None]:
    """Map a resolved segmentation config to the :data:`SETUP_COLS` cells of its result rows.

    Off-values of applicable settings are explicit (``none``, ``0``). Cells that do not apply
    stay empty: ``backbone_lr`` on frozen rows and the LoRA columns unless LoRA is on.
    """
    adaptation = seg.adaptation
    lora = adaptation is Adaptation.LORA
    columns = {
        "adaptation": adaptation.value,
        "decoder": seg.head,
        "neck": seg.neck,
        "upsampler": seg.upsampler,
        "epochs": seg.epochs,
        "head_lr": seg.learning_rate,
        "backbone_lr": None if adaptation is Adaptation.FROZEN else seg.backbone_learning_rate,
        "weight_decay": seg.weight_decay,
        "head_dropout": seg.head_dropout,
        "lora_rank": seg.lora_rank if lora else None,
        "lora_alpha": seg.lora_alpha if lora else None,
        "lora_last_blocks": seg.lora_last_blocks if lora else None,
        # No class weighting exists yet; every segmentation loss is unweighted.
        "class_weights": "none",
        "selection_metric": SELECTION_METRIC,
        "early_stopping_patience": seg.early_stopping_patience,
    }
    return {col: format_setup_value(columns[col]) for col in SETUP_COLS}


def _canonical_setup_cell(value: object) -> str:
    """Compare a numeric setup cell by value; empty and NaN cells become ``""``."""
    if value is None:
        return ""
    s = str(value).strip()
    try:
        f = float(s)
    except ValueError:  # allow-except: a malformed cell keys as its own text
        return s
    if math.isnan(f):
        return ""
    return format_setup_value(f) or ""


def sanitize_name(name: str) -> str:
    """Return ``name`` reduced to characters that are safe in a filename."""
    cleaned = _UNSAFE.sub("_", str(name)).strip("._")
    if not cleaned:
        raise ValueError(f"model name {name!r} has no filename-safe characters")
    return cleaned


def model_results_path(results_dir: str | Path, model_name: str) -> Path:
    """Return the CSV path holding ``model_name``'s results."""
    return Path(results_dir) / f"{sanitize_name(model_name)}.csv"


def load_results(
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    *,
    names: list[str] | None = None,
) -> pd.DataFrame:
    """Concatenate every per-model CSV under ``results_dir``.

    Args:
        results_dir: Directory holding ``<model name>.csv`` files.
        names: Restrict to these model names; ``None`` loads all.

    Returns:
        One DataFrame of all rows, or an empty one if nothing is stored yet.
    """
    directory = Path(results_dir)
    if names is not None:
        paths = [model_results_path(directory, n) for n in names]
        paths = [p for p in paths if p.exists()]
    else:
        paths = sorted(directory.glob("*.csv"))
    frames = []
    for path in paths:
        frame = pd.read_csv(path, dtype={"config_hash": str})
        if not frame.empty:
            frames.append(frame)
    if not frames:
        logger.warning("No results found under %s", directory)
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True, sort=False)
    df = _relabel_olmoearth_normalization(df)
    return _dedup_results(df)


def _relabel_olmoearth_normalization(df: pd.DataFrame) -> pd.DataFrame:
    """Relabel OlmoEarth rows whose ``normalization`` does not describe the run.

    OlmoEarth sets ``handles_own_normalization = True`` and overrides
    ``normalize_inputs`` to identity, so ``dataset.normalization`` never reaches
    its inputs. Rows written before :attr:`BenchModel.effective_normalization`
    existed are nonetheless stamped with whatever the config asked for, which
    makes ``bandspec_zscore`` and ``model_native`` runs of the same evaluation
    look like two measurements when they are bit-identical.
    """
    if "name" not in df.columns or "normalization" not in df.columns:
        return df
    is_olmoearth = df["name"].astype(str).str.startswith("olmoearth")
    is_zscore = df["normalization"].astype(str) == "bandspec_zscore"
    df.loc[is_olmoearth & is_zscore, "normalization"] = "model_native"
    return df


def train_only_linear_rows(df: pd.DataFrame) -> pd.Series:
    """Mark linear-probe rows whose final fit excluded the validation split.

    Only the linear probe uses ``merge_val``; KNN and segmentation rows record the run's setting
    without using it. An absent or empty cell counts as a refit on train plus validation.
    """
    merge_val = df.reindex(columns=["merge_val"])["merge_val"].astype(str).str.lower()
    return df["method"].astype(str).str.startswith("linear") & (merge_val == "false")


def _dedup_results(df: pd.DataFrame) -> pd.DataFrame:
    """Keep one row per measurement group in :data:`TEMPORAL_DEDUP_KEY_COLS`.

    A hashed row wins over an unhashed one; among hashed rows the last appended wins.
    Files without the episode, setup, or temporal columns key them as empty.
    A train-only linear probe and one refit on train plus validation are separate groups.
    """
    missing = [c for c in _BASE_DEDUP_KEY_COLS if c not in df.columns]
    if missing or "config_hash" not in df.columns:
        return df
    has_hash = df["config_hash"].fillna("").astype(str).str.len() > 0
    key_df = df.reindex(columns=list(TEMPORAL_DEDUP_KEY_COLS))
    cell_fns = [
        _canonical_setup_cell if c in _NUMERIC_KEY_COLS else _canonical_key_cell
        for c in TEMPORAL_DEDUP_KEY_COLS
    ]
    optional = list(_OPTIONAL_KEY_COLS)
    key_df[optional] = key_df[optional].astype(object).fillna("")
    key = key_df.apply(
        lambda row: tuple(fn(v) for fn, v in zip(cell_fns, row, strict=True)), axis=1
    )
    order = pd.DataFrame(
        {
            "key": key,
            "train_only": train_only_linear_rows(df),
            "has_hash": has_hash,
            "pos": range(len(df)),
        }
    )
    groups = order.sort_values(["has_hash", "pos"]).groupby(["key", "train_only"], sort=False)
    keep = groups.tail(1)["pos"]
    return df.loc[sorted(keep)].reset_index(drop=True)


def bootstrap_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_boot: int = 1000,
    ci: float = 95.0,
    seed: int | None = None,
) -> tuple[float, float, float]:
    """Bootstrapped accuracy with confidence interval. Returns (mean, ci_lower, ci_upper)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    idx = rng.integers(0, n, size=(n_boot, n))
    accs = (y_true[idx] == y_pred[idx]).mean(axis=1).astype(np.float32)
    acc_mean = float((y_true == y_pred).mean())
    lo = (100 - ci) / 2
    hi = 100 - lo
    lower = float(np.percentile(accs, lo))
    upper = float(np.percentile(accs, hi))
    return acc_mean, lower, upper


def bootstrap_map(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    n_boot: int = 1000,
    ci: float = 95.0,
    seed: int | None = None,
) -> tuple[float, float, float]:
    """Bootstrap micro-averaged mean Average Precision."""
    from sklearn.metrics import average_precision_score

    rng = np.random.default_rng(seed)
    n = len(y_true)
    map_mean = float(average_precision_score(y_true, y_scores, average="micro"))
    valid_maps: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        # Average precision needs at least one positive label.
        if yt.sum() == 0:
            continue
        valid_maps.append(average_precision_score(yt, y_scores[idx], average="micro"))
    if not valid_maps:
        return map_mean, map_mean, map_mean
    maps = np.array(valid_maps, dtype=np.float32)
    lo = (100 - ci) / 2
    hi = 100 - lo
    lower = float(np.percentile(maps, lo))
    upper = float(np.percentile(maps, hi))
    return map_mean, lower, upper


def per_class_iou(confusion: torch.Tensor) -> torch.Tensor:
    """Return each class's IoU from a confusion matrix with label rows and prediction columns.

    A class absent from the labels and never predicted has an empty union and gets NaN, which
    leaves it out of mIoU. A class absent from the labels but predicted gets 0.
    """
    confusion = confusion.to(float64_device(confusion.device)).double()
    intersection = confusion.diagonal()
    return intersection / (confusion.sum(dim=0) + confusion.sum(dim=1) - intersection)


def bootstrap_miou(
    confusion_matrices: torch.Tensor,
    n_boot: int = 1000,
    ci: float = 95.0,
    seed: int | None = None,
    *,
    exclude_labels: Collection[int] = (),
) -> tuple[float, float]:
    """Bootstrap interval for dataset-level mIoU from per-image confusion matrices.

    ``confusion_matrices`` contains one ``(C, C)`` matrix per test image.
    Resample images with replacement and compute mIoU from their summed matrix.
    Do not average per-image mIoUs. Classes in ``exclude_labels`` (such as a void class) are
    left out of each resample's class average.
    """
    if n_boot < 1:
        return float("nan"), float("nan")
    if confusion_matrices.ndim != 3 or confusion_matrices.shape[0] == 0:
        raise ValueError("Expected non-empty per-image confusion matrices with shape (N, C, C).")
    if confusion_matrices.shape[1] != confusion_matrices.shape[2]:
        raise ValueError("Confusion matrices must be square.")

    confusions = confusion_matrices.to(dtype=torch.float64, device="cpu")
    generator = torch.Generator().manual_seed(seed if seed is not None else 0)
    n_samples = len(confusions)
    excluded = list(exclude_labels)
    scores = torch.empty(n_boot, dtype=torch.float64)
    for index in range(n_boot):
        sample = torch.randint(n_samples, (n_samples,), generator=generator)
        ious = per_class_iou(confusions[sample].sum(dim=0))
        if excluded:
            ious[excluded] = float("nan")
        scores[index] = ious.nanmean()

    lower = (100.0 - ci) / 2.0
    return float(torch.nanquantile(scores, lower / 100.0)), float(
        torch.nanquantile(scores, 1 - lower / 100.0)
    )


@dataclass(kw_only=True)
class EvaluationResult:
    """Container for a single evaluation result row."""

    dataset: str
    method: str  # e.g. 'knn5', 'linear', or 'seg-linear'
    metric_name: str  # e.g. 'accuracy', 'micro_mAP', or 'mIoU'
    metric_value: float
    ci_lower: float = 0.0
    ci_upper: float = 0.0
    feature_dim: int
    best_c: float | None = None
    best_lr: float | None = None
    best_batch_size: int | None = None
    n_train: int
    n_val: int
    n_test: int
    seed: int
    model: str
    name: str
    normalization: str
    image_size: int | None
    interpolation: str
    partition: str
    bands: str
    num_classes: int
    # Config fingerprint for resume; see resume.resume_config_hash.
    config_hash: str
    c_range_start: float
    c_range_stop: float
    c_range_num: int
    merge_val: bool
    bootstrap: int
    # Keep resolution and pooling in the CSV for per-dataset resume keys (Scale-MAE).
    res: float | None = None
    pool: str | None = None
    # Segmentation setup (SETUP_COLS, text from segmentation_setup_columns; empty otherwise).
    adaptation: str | None = None
    decoder: str | None = None
    neck: str | None = None
    upsampler: str | None = None
    epochs: str | None = None
    head_lr: str | None = None
    backbone_lr: str | None = None
    weight_decay: str | None = None
    head_dropout: str | None = None
    lora_rank: str | None = None
    lora_alpha: str | None = None
    lora_last_blocks: str | None = None
    class_weights: str | None = None
    selection_metric: str | None = None
    early_stopping_patience: str | None = None
    # Segmentation-only metrics (None for classification rows)
    fw_iou: float | None = None
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None
    boundary_iou: float | None = None
    boundary_iou_width: int | None = None
    # Segmentation epoch restored for test evaluation and its validation mIoU, as
    # format_setup_value text (an int column would turn into floats beside empty cells).
    best_val_epoch: str | None = None
    best_val_miou: str | None = None
    # Calibration metrics for KNN / Linear Probing (None for segmentation rows)
    ece: float | None = None
    rms_ce: float | None = None
    mce: float | None = None
    # Post temperature-scaling calibration (Linear Probing only; None for KNN/seg)
    ece_ts: float | None = None
    rms_ce_ts: float | None = None
    mce_ts: float | None = None
    temperature: float | None = None
    calibration_n_bins: int | None = None

    def to_row(self) -> dict[str, Any]:
        """Convert to a flat dictionary suitable for CSV/DataFrame export."""
        return self.__dict__.copy()


@dataclass(kw_only=True)
class FewShotResult(EvaluationResult):
    """A linear probe trained on one few-shot episode of the training split."""

    shots: int
    episode_seed: int


@dataclass(kw_only=True)
class TemporalResult(EvaluationResult):
    """A time-series segmentation row, stored in ``temporal/<model name>.csv``.

    The :data:`TEMPORAL_COLS` cells are text from :func:`temporal_setup_columns`. A head trained
    with a step budget records it in ``train_steps``, leaves ``epochs`` empty, and records the
    optimizer step of its restored weights in ``best_val_epoch``.
    """

    input_config: str
    temporal_steps: str | None = None
    cloud_mask: str
    encoder_mode: str
    aggregator: str
    positional_encoding: str
    decoder_widths: str
    label_ratio: str
    train_steps: str | None = None


def temporal_setup_columns(temporal: TemporalConfig) -> dict[str, str | None]:
    """Map a temporal config to the :data:`TEMPORAL_COLS` cells of its result rows."""
    columns: dict[str, object] = {
        "input_config": temporal.input_config,
        "temporal_steps": temporal.steps,
        "cloud_mask": "scl" if temporal.cloud_mask else "none",
        "encoder_mode": temporal.encoder_mode,
        "aggregator": temporal.aggregator,
        "positional_encoding": temporal.positional_encoding,
        "decoder_widths": "-".join(str(width) for width in temporal.decoder_widths),
        "label_ratio": temporal.label_ratio,
        "train_steps": temporal.train_steps,
    }
    return {col: format_setup_value(columns[col]) for col in TEMPORAL_COLS}


def _replace_csv(path: str, contents: str) -> None:
    """Publish a fully written replacement without modifying the existing file on failure."""
    destination = Path(path)
    mode = stat.S_IMODE(destination.stat().st_mode)
    staged_path: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w",
            newline="",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as replacement:
            staged_path = Path(replacement.name)
            replacement.write(contents)
            replacement.flush()
            staged_path.chmod(mode)
            os.fsync(replacement.fileno())
        os.replace(staged_path, destination)
    finally:
        if staged_path is not None:
            staged_path.unlink(missing_ok=True)


def append_rows_atomic(path: str, rows: list[dict[str, Any]]) -> None:
    """Append CSV rows under a file lock, extending the schema when needed.

    Write the header for an empty or new file. Append in the file's column order when it
    already has every column of the rows, leaving its other columns empty. Otherwise, stage
    and atomically replace the file with all old and new columns, copying existing cells
    verbatim.

    Args:
        path: Output CSV path; created if missing.
        rows: List of dicts to append.  All dicts should share the same keys.
    """
    from filelock import FileLock

    if not rows:
        return
    with FileLock(f"{path}.lock"):
        _append_rows_locked(path, pd.DataFrame(rows))


def _append_rows_locked(path: str, df_local: pd.DataFrame) -> None:
    """Append ``df_local`` to ``path``; the caller holds the CSV's file lock."""
    fd = os.open(path, os.O_RDWR | os.O_CREAT)
    # Disable newline translation to avoid blank CSV rows on Windows.
    with os.fdopen(fd, "r+", newline="", closefd=True) as f:
        f.seek(0, os.SEEK_END)
        empty = f.tell() == 0
        buf = io.StringIO()
        if empty:
            df_local.to_csv(buf, header=True, index=False)
            f.write(buf.getvalue())
        else:
            f.seek(0)
            existing_df = pd.read_csv(f, dtype=str, keep_default_na=False)
            if set(df_local.columns) <= set(existing_df.columns):
                df_local.reindex(columns=existing_df.columns).to_csv(buf, header=False, index=False)
                f.seek(0, os.SEEK_END)
                f.write(buf.getvalue())
            else:
                extra = [c for c in existing_df.columns if c not in df_local.columns]
                ordered = list(df_local.columns) + extra
                logger.warning(
                    "CSV schema drift detected at %s: existing columns %s, "
                    "new columns %s. Rewriting with unioned schema %s.",
                    path,
                    list(existing_df.columns),
                    list(df_local.columns),
                    ordered,
                )
                existing_df.reindex(columns=ordered, fill_value="").to_csv(
                    buf, header=True, index=False
                )
                df_local.reindex(columns=ordered).to_csv(buf, header=False, index=False)
                # Windows requires the destination handle to close before replacement.
                f.close()
                _replace_csv(path, buf.getvalue())
                return
        f.flush()
        os.fsync(f.fileno())


@dataclass(frozen=True)
class TemporalSidecar:
    """Arrays stored beside a :class:`TemporalResult` row.

    Attributes:
        confusion: Pooled test confusion matrix (K, K), int64, true labels as rows.
        sample_miou: Each test sample's mIoU (N,), float64; NaN for samples without a scored
            class. Its NaN-skipping mean is the per-sample mIoU.
    """

    confusion: np.ndarray
    sample_miou: np.ndarray


def temporal_row_id(row: Mapping[str, object]) -> str:
    """Return a short hash of a temporal row's :data:`TEMPORAL_DEDUP_KEY_COLS` and ``config_hash``.

    Rows with different config hashes get separate sidecars, so a superseded row keeps its own
    arrays until the row replacing it is stored; only a rerun with an identical config hash
    overwrites a sidecar. Missing, ``None``, and NaN cells key as empty.
    """
    cells = []
    for col in (*TEMPORAL_DEDUP_KEY_COLS, "config_hash"):
        value = row.get(col)
        if value is None or (isinstance(value, float) and math.isnan(value)):
            cell = ""
        elif col in _NUMERIC_KEY_COLS:
            cell = _canonical_setup_cell(value)
        else:
            cell = _canonical_key_cell(value)
        if cell or col not in _SET_ONLY_ID_COLS:
            cells.append(cell)
    return hashlib.sha256(json.dumps(cells).encode()).hexdigest()[:16]


def temporal_sidecar_path(csv_path: str | Path, row: Mapping[str, object]) -> Path:
    """Return the sidecar of ``row`` stored with ``csv_path``: ``<csv dir>/<csv stem>/<id>.npz``.

    Args:
        csv_path: CSV holding the temporal rows, normally ``temporal/<model name>.csv``.
        row: A temporal result row, as written or as read back from the CSV.
    """
    path = Path(csv_path)
    return path.parent / path.stem / f"{temporal_row_id(row)}.npz"


def _save_npz_atomic(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    staged_path: Path | None = None
    try:
        with NamedTemporaryFile(
            dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
        ) as staged:
            staged_path = Path(staged.name)
            np.savez(staged, **cast("dict[str, Any]", arrays))
            staged.flush()
            os.fsync(staged.fileno())
        os.replace(staged_path, path)
    finally:
        if staged_path is not None:
            staged_path.unlink(missing_ok=True)


def write_temporal_result(
    csv_path: str | Path,
    result: TemporalResult,
    *,
    confusion: np.ndarray | torch.Tensor,
    sample_miou: np.ndarray | torch.Tensor,
) -> Path:
    """Append a temporal row to ``csv_path`` and store its sidecar arrays.

    Both writes happen under the CSV's file lock, the sidecar first, so a stored row always has
    its own arrays. An interrupted write leaves at most a sidecar without a row, which leaves
    every stored row's arrays untouched unless it repeats the same config hash.

    Args:
        csv_path: Temporal results CSV, normally ``<output root>/temporal/<model name>.csv``.
        result: The row to append.
        confusion: Pooled test confusion matrix (K, K), true labels as rows.
        sample_miou: Per-sample test mIoUs (N,).

    Returns:
        The sidecar path.
    """
    confusion = torch.as_tensor(confusion).cpu().numpy().astype(np.int64)
    sample_miou = torch.as_tensor(sample_miou).cpu().numpy().astype(np.float64)
    if confusion.ndim != 2 or confusion.shape[0] != confusion.shape[1]:
        raise ValueError(f"Expected a square (K, K) confusion matrix, got {confusion.shape}")
    if sample_miou.ndim != 1:
        raise ValueError(f"Expected per-sample mIoUs of shape (N,), got {sample_miou.shape}")
    from filelock import FileLock

    row = result.to_row()
    sidecar = temporal_sidecar_path(csv_path, row)
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    with FileLock(f"{csv_path}.lock"):
        _save_npz_atomic(sidecar, {"confusion": confusion, "sample_miou": sample_miou})
        _append_rows_locked(str(csv_path), pd.DataFrame([row]))
    return sidecar


def load_temporal_sidecar(csv_path: str | Path, row: Mapping[str, object]) -> TemporalSidecar:
    """Load the sidecar arrays of a temporal row written by :func:`write_temporal_result`.

    Args:
        csv_path: CSV holding the row.
        row: The row, including its ``config_hash``, for example the winning record of
            :func:`load_results` on the CSV's directory.

    Returns:
        The stored arrays.
    """
    with np.load(temporal_sidecar_path(csv_path, row)) as arrays:
        return TemporalSidecar(confusion=arrays["confusion"], sample_miou=arrays["sample_miou"])


@dataclass(frozen=True)
class TemporalRegressionSidecar:
    """Arrays stored beside each row of a time-series regression run.

    Attributes:
        sample_rmse: Each test sample's RMSE over its valid target pixels (N,), float64; NaN for
            samples without one. Its NaN-skipping mean is the ``RMSE`` row's value.
        sample_pixels: Each test sample's valid target pixels (N,), int64, so the pooled RMSE is
            ``sqrt(nansum(sample_rmse**2 * sample_pixels) / sum(sample_pixels))``.
    """

    sample_rmse: np.ndarray
    sample_pixels: np.ndarray


def write_temporal_regression_result(
    csv_path: str | Path,
    results: Sequence[TemporalResult],
    *,
    sample_rmse: np.ndarray | torch.Tensor,
    sample_pixels: np.ndarray | torch.Tensor,
) -> list[Path]:
    """Append the rows of one regression run to ``csv_path``, each with the same sidecar arrays.

    As in :func:`write_temporal_result`, everything is written under the CSV's file lock, the
    sidecars first, and the rows are appended together.

    Args:
        csv_path: Temporal results CSV, normally ``<output root>/temporal/<model name>.csv``.
        results: The rows of the run, such as its ``RMSE`` and ``RMSE_pooled`` rows.
        sample_rmse: Per-sample test RMSEs (N,).
        sample_pixels: Per-sample valid test pixels (N,).

    Returns:
        The sidecar path of each row.
    """
    arrays = {
        "sample_rmse": torch.as_tensor(sample_rmse).cpu().numpy().astype(np.float64),
        "sample_pixels": torch.as_tensor(sample_pixels).cpu().numpy().astype(np.int64),
    }
    if (
        arrays["sample_rmse"].ndim != 1
        or arrays["sample_rmse"].shape != arrays["sample_pixels"].shape
    ):
        raise ValueError("Expected per-sample RMSEs and pixel counts of the same shape (N,)")
    if not results:
        raise ValueError("Expected at least one result row")
    from filelock import FileLock

    rows = [result.to_row() for result in results]
    sidecars = [temporal_sidecar_path(csv_path, row) for row in rows]
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    with FileLock(f"{csv_path}.lock"):
        for sidecar in sidecars:
            _save_npz_atomic(sidecar, arrays)
        _append_rows_locked(str(csv_path), pd.DataFrame(rows))
    return sidecars


def load_temporal_regression_sidecar(
    csv_path: str | Path, row: Mapping[str, object]
) -> TemporalRegressionSidecar:
    """Load the sidecar arrays of a row written by :func:`write_temporal_regression_result`.

    Args:
        csv_path: CSV holding the row.
        row: The row, including its ``config_hash``.

    Returns:
        The stored arrays.
    """
    with np.load(temporal_sidecar_path(csv_path, row)) as arrays:
        return TemporalRegressionSidecar(
            sample_rmse=arrays["sample_rmse"],
            sample_pixels=arrays["sample_pixels"],
        )
