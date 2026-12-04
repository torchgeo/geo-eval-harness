#!/usr/bin/env python3
"""Measure eval-matched per-dataset compute cost for dataset-adaptive models.

Profiles each evaluated ``(model, dataset, bands, image_size, task, head)``
configuration recorded in ``results/models/*.csv`` using the model preset's
actual ``for_dataset(dataset)`` overrides and the dataset's native tile size,
with synthetic float32 inputs on the same single-GPU timing protocol as
``experiments/run_compute_cost_sweep.py``.
"""

import argparse
import csv
import hashlib
import json
import logging
import math
import os
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from geo_eval_harness.bands import BandCompatibilityError, BandSpec
from geo_eval_harness.config.catalog import list_model_configs
from geo_eval_harness.config.presets import (
    NORMALIZATIONS,
    ModelPreset,
    build_model,
    load_model_preset,
)
from geo_eval_harness.config.schema import ModelConfig
from geo_eval_harness.datasets import get_bench_dataset_class
from geo_eval_harness.devices import gpu_name, resolve_device
from geo_eval_harness.flops_identity import _package_versions, source_fingerprint
from geo_eval_harness.flops_pipeline import (
    _free,
    _measure_backbone,
    _n_tokens,
    _probe_gflops,
    _segmentation_row,
)
from geo_eval_harness.flops_segmentation import resolve_pyramid_neck
from geo_eval_harness.model_profile import ProfileTiming
from geo_eval_harness.results import append_rows_atomic

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]

DEFAULT_ADAPTIVE_PREFIXES: tuple[str, ...] = (
    "anysat_",
    "olmoearth_",
    "ramen_",
    "tgeo_panopticon",
    "tgeo_scalemae_",
    "thor_",
    "universat_",
)

# Native square tile side (pixels) of each benchmark dataset before any resize.
NATIVE_TILE_SIZE: dict[str, int] = {
    "aid": 600,
    "benv2": 120,
    "bigearthnet-l": 40,
    "bright-post-sar": 1024,
    "bright-post-sar-rgb": 1024,
    "burn_scars": 512,
    "caffe": 512,
    "cloudsen12": 512,
    "dynamic_earthnet": 1024,
    "eurosat": 64,
    "eurosat-l": 22,
    "eurosat-l-spatial": 22,
    "eurosat-sar": 64,
    "eurosat-sar-spatial": 64,
    "eurosat-spatial": 64,
    "flair2": 512,
    "forestnet": 332,
    "fotw": 256,
    "hotosm_buildings": 256,
    "infrabench-cls": 60,
    "kuro_siwo": 224,
    "lc100-l": 224,
    "levir-cd-post": 256,
    "loveda": 1024,
    "m-bigearthnet": 120,
    "m-brick-kiln": 64,
    "m-eurosat": 64,
    "m-forestnet": 332,
    "m-pv4ger": 320,
    "m-so2sat": 32,
    "open_cities": 512,
    "openearthmap-sar": 1024,
    "oscd-post": 256,
    "pastis": 128,
    "planteur": 128,
    "resisc45": 256,
    "sen1floods11-s1": 512,
    "sen1floods11-s2": 512,
    "so2sat": 32,
    "spacenet2": 650,
    "spacenet7": 512,
    "treesatai": 304,
    "ucmerced": 256,
}

TREESATAI_S12_NATIVE_SIZE = 6
_SAR_TOKENS = frozenset({"vv", "vh", "hh", "hv", "sar", "vv_vh"})

EVAL_COMPUTE_COLUMNS: tuple[str, ...] = (
    "model",
    "name",
    "model_preset",
    "dataset",
    "eval_bands",
    "band_bucket",
    "n_channels",
    "eval_image_size",
    "native_image_size",
    "effective_image_size",
    "num_classes",
    "task",
    "head_type",
    "gflops_backbone",
    "gflops_head",
    "gflops_probe",
    "gflops_total",
    "params_backbone_m",
    "params_head_m",
    "params_probe_m",
    "feature_dim",
    "pool",
    "n_tokens",
    "throughput_samples_per_sec",
    "latency_ms_per_batch_p50",
    "peak_gpu_mem_gb",
    "reserved_gpu_mem_gb",
    "timing_batch_size",
    "measured_at",
    "config_hash",
    "normalization",
    "device",
    "gpu_name",
    "torch_version",
    "source_hash",
    "package_versions",
    "precision",
    "flops_convention",
    "flops_coverage",
    "warmup",
    "measurements",
    "neck",
    "neck_norm",
    "layers",
    "feature_shapes",
)

EVAL_KEY_COLUMNS: tuple[str, ...] = (
    "name",
    "dataset",
    "eval_bands",
    "effective_image_size",
    "task",
    "head_type",
    "config_hash",
)


@dataclass(frozen=True)
class EvalComputeJob:
    """One evaluated ``(model, dataset, bands, size)`` configuration to profile."""

    name: str
    preset_id: str
    dataset: str
    eval_bands: str
    eval_image_size: int | None
    native_image_size: int
    effective_image_size: int
    eval_res: float | None
    do_classification: bool
    seg_heads: tuple[str, ...]


def preset_by_result_name() -> dict[str, str]:
    """Map checked-in result ``name`` values back to catalog preset IDs."""
    mapping: dict[str, str] = {}
    for preset_id in list_model_configs():
        preset = load_model_preset(ModelConfig(name=preset_id))
        mapping[preset.name] = preset_id
    return mapping


def select_eval_band_specs(dataset: str, eval_bands: str) -> list[BandSpec]:
    """Resolve exact ``BandSpec`` channels matching a recorded ``bands`` string."""
    bench = get_bench_dataset_class(dataset)()
    if eval_bands == "rgb":
        return bench.select_band_specs(bench.rgb_bands)
    if eval_bands in ("all", ""):
        return bench.select_band_specs(None)
    return bench.select_band_specs(
        [token.strip() for token in eval_bands.split(",") if token.strip()]
    )


def band_bucket(eval_bands: str, specs: list[BandSpec]) -> str:
    """Classify a band selection into ``rgb``, ``sar``, or ``ms``."""
    if eval_bands == "rgb":
        return "rgb"
    sensors = {spec.sensor for spec in specs}
    if sensors and sensors <= {"s1", "sar", "s1_asc", "s1_desc"}:
        return "sar"
    tokens = {token.strip().lower() for token in eval_bands.split(",") if token.strip()}
    if tokens and tokens <= _SAR_TOKENS:
        return "sar"
    return "ms"


def resolve_native_size(dataset: str, specs: list[BandSpec]) -> int:
    """Return the native spatial side length for *dataset* and its selected channels."""
    if dataset == "treesatai" and not any(spec.sensor == "aerial" for spec in specs):
        return TREESATAI_S12_NATIVE_SIZE
    if dataset not in NATIVE_TILE_SIZE:
        raise KeyError(f"Missing native tile size for dataset {dataset!r}")
    return NATIVE_TILE_SIZE[dataset]


def _parse_optional_int(raw: str) -> int | None:
    cleaned = raw.strip()
    return None if not cleaned else int(float(cleaned))


def _parse_optional_float(raw: str) -> float | None:
    cleaned = raw.strip()
    return None if not cleaned else float(cleaned)


def discover_eval_jobs(models: list[str] | None = None) -> list[EvalComputeJob]:
    """Collect unique evaluated configs from ``results/models/*.csv``."""
    name_to_preset = preset_by_result_name()
    selected_names = set(models) if models else None
    jobs: list[EvalComputeJob] = []

    for csv_path in sorted((ROOT / "results" / "models").glob("*.csv")):
        name = csv_path.stem
        if selected_names is not None:
            if name not in selected_names and name_to_preset.get(name) not in selected_names:
                continue
        elif not any(name.startswith(prefix) for prefix in DEFAULT_ADAPTIVE_PREFIXES):
            continue
        preset_id = name_to_preset.get(name)
        if preset_id is None:
            logger.warning("Skipping %s: no matching catalog preset", name)
            continue
        jobs.extend(_jobs_for_model_csv(csv_path, name, preset_id))
    return jobs


def _jobs_for_model_csv(csv_path: Path, name: str, preset_id: str) -> list[EvalComputeJob]:
    """Extract grouped classification and frozen segmentation jobs from one CSV."""
    cls_flags: dict[tuple[str, str, int | None, float | None], bool] = defaultdict(bool)
    seg_heads: dict[tuple[str, str, int | None, float | None], set[str]] = defaultdict(set)

    with csv_path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            method = row["method"]
            if method.startswith("seg-"):
                if row.get("adaptation") not in ("", "frozen", None):
                    continue
                key = (
                    row["dataset"],
                    row["bands"],
                    _parse_optional_int(row.get("image_size", "")),
                    _parse_optional_float(row.get("res", "")),
                )
                seg_heads[key].add(method.removeprefix("seg-"))
            elif method in ("knn5", "linear"):
                key = (
                    row["dataset"],
                    row["bands"],
                    _parse_optional_int(row.get("image_size", "")),
                    _parse_optional_float(row.get("res", "")),
                )
                cls_flags[key] = True

    all_keys = sorted(
        set(cls_flags) | set(seg_heads),
        key=lambda k: (k[0], k[1], -1 if k[2] is None else k[2], -1.0 if k[3] is None else k[3]),
    )
    jobs: list[EvalComputeJob] = []
    for dataset, eval_bands, eval_size, eval_res in all_keys:
        specs = select_eval_band_specs(dataset, eval_bands)
        native_size = resolve_native_size(dataset, specs)
        effective_size = native_size if eval_size is None else eval_size
        jobs.append(
            EvalComputeJob(
                name=name,
                preset_id=preset_id,
                dataset=dataset,
                eval_bands=eval_bands,
                eval_image_size=eval_size,
                native_image_size=native_size,
                effective_image_size=effective_size,
                eval_res=eval_res,
                do_classification=cls_flags[(dataset, eval_bands, eval_size, eval_res)],
                seg_heads=tuple(sorted(seg_heads[(dataset, eval_bands, eval_size, eval_res)])),
            )
        )
    return jobs


def resolve_job_preset(job: EvalComputeJob) -> ModelPreset:
    """Resolve the model preset for *job*'s exact dataset and recorded overrides."""
    preset = load_model_preset(ModelConfig(name=job.preset_id)).for_dataset(job.dataset)
    if job.eval_res is not None:
        preset = preset.model_copy(update={"kwargs": {**preset.kwargs, "res": job.eval_res}})
    updated_input = preset.input.model_copy(update={"image_size": job.eval_image_size})
    return preset.model_copy(update={"input": updated_input})


def eval_config_hash(
    job: EvalComputeJob,
    preset: ModelPreset,
    device: torch.device,
    timing: ProfileTiming,
) -> dict[str, Any]:
    """Compute stable identity and provenance metadata for an eval compute cell."""
    hardware = gpu_name(device)
    packages = _package_versions()
    src_hash = source_fingerprint()
    identity = {
        "dataset": job.dataset,
        "eval_bands": job.eval_bands,
        "eval_image_size": job.eval_image_size,
        "native_image_size": job.native_image_size,
        "effective_image_size": job.effective_image_size,
        "preset": preset.model_dump(mode="json"),
        "timing": {
            "batch_size": timing.batch_size,
            "n_warmup": timing.n_warmup,
            "n_measure": timing.n_measure,
        },
        "gpu_name": hardware,
        "package_versions": packages,
        "source_hash": src_hash,
    }
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return {
        "config_hash": digest,
        "model_preset": job.preset_id,
        "normalization": preset.input.normalization,
        "device": str(device),
        "gpu_name": hardware,
        "torch_version": torch.__version__,
        "source_hash": src_hash,
        "package_versions": json.dumps(packages, sort_keys=True),
        "precision": "float32",
        "flops_convention": "one multiply-add is two operations",
        "flops_coverage": "registered operators only; total coverage unverified",
        "warmup": timing.n_warmup,
        "measurements": timing.n_measure,
    }


def load_completed_keys(path: Path) -> set[tuple[str, ...]]:
    """Read already-measured finite cells from *path*."""
    if not path.exists():
        return set()
    completed: set[tuple[str, ...]] = set()
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            vals = (row.get("gflops_total"), row.get("throughput_samples_per_sec"))
            if any(v in (None, "") for v in vals):
                continue
            gflops, tps = float(vals[0]), float(vals[1])
            if math.isfinite(gflops) and gflops >= 0 and math.isfinite(tps) and tps > 0:
                completed.add(tuple(str(row.get(col, "")) for col in EVAL_KEY_COLUMNS))
    return completed


def _key_for(base_meta: dict[str, Any], task: str, head_type: str = "") -> tuple[str, ...]:
    row = {**base_meta, "task": task, "head_type": head_type}
    return tuple(str(row.get(col, "")) for col in EVAL_KEY_COLUMNS)


def _format_row(base_meta: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = dict.fromkeys(EVAL_COMPUTE_COLUMNS)
    row.update({k: v for k, v in base_meta.items() if k in row})
    row.update({k: v for k, v in payload.items() if k in row})
    return row


def _measure_cls_cell(
    model: torch.nn.Module,
    base_meta: dict[str, Any],
    device: torch.device,
    timing: ProfileTiming,
) -> dict[str, Any]:
    n_channels = int(base_meta["n_channels"])
    image_size = int(base_meta["effective_image_size"])
    metrics, used_batch = _measure_backbone(model, n_channels, image_size, device, timing)
    gflops_bb = metrics["gflops"]
    gflops_probe, params_probe_m, feat_dim = _probe_gflops(
        model,
        (n_channels, image_size, image_size),
        device,
        "linear",
        int(base_meta["num_classes"]),
    )
    return _format_row(
        base_meta,
        {
            "task": "classification",
            "head_type": "",
            "gflops_backbone": gflops_bb,
            "gflops_probe": gflops_probe,
            "gflops_total": None if gflops_bb is None else gflops_bb + gflops_probe,
            "params_backbone_m": metrics["params_m"],
            "params_probe_m": params_probe_m,
            "feature_dim": feat_dim,
            "pool": getattr(model, "pool", None),
            "n_tokens": _n_tokens(model, image_size),
            "throughput_samples_per_sec": metrics["throughput_samples_per_sec"],
            "latency_ms_per_batch_p50": metrics["latency_ms_per_batch_p50"],
            "peak_gpu_mem_gb": metrics["peak_gpu_mem_gb"],
            "reserved_gpu_mem_gb": metrics["reserved_gpu_mem_gb"],
            "timing_batch_size": used_batch,
            "measured_at": datetime.now(UTC).isoformat(timespec="seconds"),
        },
    )


@dataclass(frozen=True)
class _CellRuntime:
    """Shared device and timing configuration for measuring cells of one job."""

    device: torch.device
    timing: ProfileTiming


def _measure_seg_cell(
    model: torch.nn.Module,
    preset: ModelPreset,
    head_type: str,
    base_meta: dict[str, Any],
    runtime: _CellRuntime,
) -> dict[str, Any]:
    settings = preset.segmentation.model_copy(update={"head": head_type})
    settings = resolve_pyramid_neck(model, settings)
    seg_meta = {
        **base_meta,
        "band_config": base_meta["eval_bands"],
        "image_size": base_meta["effective_image_size"],
    }
    raw = _segmentation_row(model, settings, seg_meta, runtime.device, runtime.timing)
    return _format_row(base_meta, raw)


def run_job_in_process(
    job: EvalComputeJob,
    output_csv: Path,
    device: torch.device,
    timing: ProfileTiming,
    completed: set[tuple[str, ...]],
) -> dict[str, Any]:
    """Measure all pending cells for *job* and append them atomically."""
    preset = resolve_job_preset(job)
    specs = select_eval_band_specs(job.dataset, job.eval_bands)
    bench = get_bench_dataset_class(job.dataset)()
    meta = {
        **eval_config_hash(job, preset, device, timing),
        "model": preset.target,
        "name": job.name,
        "dataset": job.dataset,
        "eval_bands": job.eval_bands,
        "band_bucket": band_bucket(job.eval_bands, specs),
        "n_channels": len(specs),
        "eval_image_size": "" if job.eval_image_size is None else job.eval_image_size,
        "native_image_size": job.native_image_size,
        "effective_image_size": job.effective_image_size,
        "num_classes": bench.num_classes,
    }
    need_cls = job.do_classification and _key_for(meta, "classification") not in completed
    need_heads = [h for h in job.seg_heads if _key_for(meta, "segmentation", h) not in completed]
    if not need_cls and not need_heads:
        return {"job": _job_label(job), "status": "skipped_complete", "written": 0, "errors": []}

    norm_key = preset.input.normalization
    normalization = "identity" if norm_key == "none" else NORMALIZATIONS[norm_key]
    runtime = _CellRuntime(device=device, timing=timing)
    resized_from = (
        None if job.eval_image_size is None else (job.native_image_size, job.native_image_size)
    )
    errors: list[str] = []
    written = 0
    model = None
    try:
        model = build_model(
            preset,
            bands=specs,
            normalization=normalization,
            native_image_size=job.native_image_size,
            resized_from=resized_from,
        )
        model.to(device).eval()
        model.probe_input_size = job.effective_image_size
        if need_cls:
            row = _measure_cls_cell(model, meta, device, timing)
            append_rows_atomic(str(output_csv), [row])
            completed.add(_key_for(meta, "classification"))
            written += 1
        for head in need_heads:
            try:
                seg_row = _measure_seg_cell(model, preset, head, meta, runtime)
                append_rows_atomic(str(output_csv), [seg_row])
                completed.add(_key_for(meta, "segmentation", head))
                written += 1
            except (
                torch.OutOfMemoryError,
                RuntimeError,
                ValueError,
            ) as exc:  # allow-except: isolate failed head
                errors.append(f"seg-{head}: {type(exc).__name__}: {exc}")
                _free(device)
    except (
        BandCompatibilityError,
        torch.OutOfMemoryError,
        RuntimeError,
        ValueError,
    ) as exc:  # allow-except: isolate failed dataset job
        errors.append(f"build/cls: {type(exc).__name__}: {exc}")
    finally:
        if model is not None:
            del model
        _free(device)
    status = "complete" if not errors else ("partial" if written > 0 else "failed")
    return {"job": _job_label(job), "status": status, "written": written, "errors": errors}


def _job_label(job: EvalComputeJob) -> str:
    return f"{job.name}__{job.dataset}__{job.eval_bands}__{job.effective_image_size}"


def _write_json(path: Path, value: object) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, default=str) + "\n")
    tmp.replace(path)


def _sync_s3(output_dir: Path, s3_prefix: str | None) -> None:
    if s3_prefix:
        subprocess.run(
            ["aws", "s3", "sync", str(output_dir), s3_prefix, "--only-show-errors"],
            check=True,
        )


def _run_worker(args: argparse.Namespace, jobs: list[EvalComputeJob]) -> int:
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    torch.manual_seed(0)
    device = resolve_device(args.device)
    timing = ProfileTiming(
        batch_size=args.batch_size, n_warmup=args.warmup, n_measure=args.measurements
    )
    output_csv = args.output / "eval_compute_cost.csv"
    completed = load_completed_keys(output_csv)
    reports = []
    for index, job in enumerate(jobs):
        started = time.monotonic()
        rep = run_job_in_process(job, output_csv, device, timing, completed)
        rep["seconds"] = round(time.monotonic() - started, 3)
        reports.append(rep)
        logger.info(
            "  [%d/%d] %s: %s (+%d rows, %.1fs)%s",
            index + 1,
            len(jobs),
            rep["job"],
            rep["status"],
            rep["written"],
            rep["seconds"],
            f" errors={rep['errors']}" if rep["errors"] else "",
        )
    _write_json(args.output / "logs" / f"{args.worker_model}.json", reports)
    return 0 if all(r["status"] in ("complete", "skipped_complete") for r in reports) else 1


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="*", default=[])
    parser.add_argument("--worker-model", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--measurements", type=int, default=20)
    parser.add_argument("--model-timeout", type=int, default=1800)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "eval_compute_sweep")
    parser.add_argument("--s3-prefix", default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    """Discover evaluated configs and profile each model in an isolated subprocess."""
    args = _parse_args()
    args.output = args.output.resolve()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    (args.output / "logs").mkdir(parents=True, exist_ok=True)

    if args.worker_model:
        jobs = discover_eval_jobs([args.worker_model])
        return _run_worker(args, jobs)

    jobs = discover_eval_jobs(args.models or None)
    by_model: dict[str, list[EvalComputeJob]] = defaultdict(list)
    for job in jobs:
        by_model[job.name].append(job)

    manifest = {
        "source_hash": source_fingerprint(),
        "models": len(by_model),
        "jobs": len(jobs),
        "cells": sum(int(j.do_classification) + len(j.seg_heads) for j in jobs),
        "per_model": {
            name: [
                {
                    "dataset": j.dataset,
                    "eval_bands": j.eval_bands,
                    "eval_image_size": j.eval_image_size,
                    "native_image_size": j.native_image_size,
                    "effective_image_size": j.effective_image_size,
                    "eval_res": j.eval_res,
                    "classification": j.do_classification,
                    "seg_heads": list(j.seg_heads),
                }
                for j in model_jobs
            ]
            for name, model_jobs in sorted(by_model.items())
        },
    }
    _write_json(args.output / "manifest.json", manifest)
    logger.info(
        "Prepared %d models, %d jobs, %d cells",
        manifest["models"],
        manifest["jobs"],
        manifest["cells"],
    )
    if args.dry_run:
        return 0

    summary_rows = []
    for idx, (model_name, model_jobs) in enumerate(sorted(by_model.items()), 1):
        started = time.monotonic()
        log_path = args.output / "logs" / f"{model_name}.log"
        cmd = [
            sys.executable,
            __file__,
            "--worker-model",
            model_name,
            "--device",
            args.device,
            "--batch-size",
            str(args.batch_size),
            "--warmup",
            str(args.warmup),
            "--measurements",
            str(args.measurements),
            "--output",
            str(args.output),
        ]
        try:
            with log_path.open("w") as log:
                res = subprocess.run(
                    cmd,
                    cwd=ROOT,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=args.model_timeout,
                    check=False,
                )
            rc = res.returncode
        except subprocess.TimeoutExpired:  # allow-except: retain timed-out model as failed
            rc = 124
        elapsed = round(time.monotonic() - started, 2)
        summary_rows.append(
            {"model": model_name, "jobs": len(model_jobs), "rc": rc, "seconds": elapsed}
        )
        _write_json(args.output / "summary.json", summary_rows)
        logger.info(
            "[%d/%d] %s (%d jobs): rc=%d (%.1fs)",
            idx,
            len(by_model),
            model_name,
            len(model_jobs),
            rc,
            elapsed,
        )
        _sync_s3(args.output, args.s3_prefix)

    return 0 if all(r["rc"] == 0 for r in summary_rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
