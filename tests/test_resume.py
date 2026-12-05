"""Regression tests for resume hashing and metric completeness."""

import hashlib
import json
import logging
from pathlib import Path

import pandas as pd
import pytest

from geo_eval_harness.config.presets import ModelPreset, merge_settings, resolve_run_config
from geo_eval_harness.config.run import RunConfig
from geo_eval_harness.datasets import get_bench_dataset_class
from geo_eval_harness.results import append_rows_atomic, load_results
from geo_eval_harness.resume import (
    ResumeState,
    few_shot_config_hash,
    intrinsic_dim_config_hash,
    load_completed,
    plan_dataset_run,
    profile_config_hash,
    resume_config_hash,
)
from tests.support.runner import _resume_row

_SWINV2_L_512 = {"auto_resize": False, "img_size": 512}


def _cfg(**sections) -> RunConfig:
    return RunConfig.model_validate(
        merge_settings({"model": {"name": "rcf"}, "datasets": ["m-eurosat"]}, sections)
    )


def _hash(config: RunConfig, dataset: str = "m-eurosat") -> str:
    resolved, preset = resolve_run_config(config, dataset)
    return resume_config_hash(resolved, preset, task=get_bench_dataset_class(dataset).task)


def _seg_hash(config: RunConfig) -> str:
    return _hash(config, "burn_scars")


def _hash_without_epoch_selection(config: RunConfig, preset: ModelPreset) -> str:
    """Reproduce the frozen-probe hash payload before segmentation selected an epoch."""
    assert config.segmentation.lora_rank is None
    payload = {
        "schema_version": config.schema_version,
        "model": {
            "name": preset.name,
            "target": preset.target.replace("geo_eval_harness.", "torchgeo_bench.", 1),
            "kwargs": preset.kwargs,
        },
        "input": config.input.model_dump(mode="json"),
        "classification": config.classification.model_dump(
            mode="json", exclude={"methods", "feature_standardize"}
        ),
        "segmentation": config.segmentation.model_dump(
            mode="json",
            exclude={
                "lora_rank",
                "lora_target_modules",
                "lora_alpha",
                "lora_last_blocks",
                "backbone_learning_rate",
                "neck",
                "neck_norm",
                "upsampler",
                "weight_decay",
                "head_dropout",
                "full_finetune",
                "early_stopping_patience",
                "feature_standardize",
                "gradient_checkpointing",
                "amp",
                "sweep_learning_rates",
                "sweep_weight_decays",
            },
        ),
        "runtime": config.runtime.model_dump(mode="json", include={"seed", "batch_size"}),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode()).hexdigest()[:16]


@pytest.mark.parametrize(
    "overrides",
    [
        {"profile": {"enabled": True, "cpu_throughput": {"enabled": True}}},
        {"intrinsic_dim": {"enabled": True}},
        {"datasets": ["m-forestnet"]},
        {"output": {"resume": True}},
        {"output": {"epoch_metrics": "curves.jsonl"}},
        {"runtime": {"device": "cpu", "workers": 0}},
        {"classification": {"knn_device": "cpu"}},
    ],
    ids=[
        "profile-pass",
        "intrinsic-dim-pass",
        "dataset-selection",
        "resume-toggle",
        "epoch-metrics-path",
        "execution",
        "knn-device",
    ],
)
def test_config_hash_ignores_run_selection_and_additive_passes(overrides: dict) -> None:
    assert _hash(_cfg()) == _hash(_cfg(**overrides))


@pytest.mark.parametrize(("precision", "hashed"), [("highest", False), ("high", True)])
def test_matmul_precision_is_hashed_only_when_not_the_default(
    monkeypatch: pytest.MonkeyPatch, precision: str, *, hashed: bool
) -> None:
    payloads = []
    dumps = json.dumps
    monkeypatch.setattr(
        "geo_eval_harness.resume.json.dumps",
        lambda payload, **kwargs: payloads.append(payload) or dumps(payload, **kwargs),
    )
    _hash(_cfg(runtime={"matmul_precision": precision}))
    assert ("matmul_precision" in payloads[-1]["runtime"]) is hashed


def test_config_hash_ignores_output_paths_and_method_selection() -> None:
    assert _hash(_cfg()) == _hash(
        _cfg(
            classification={"methods": ["linear"]},
            output={"directory": "other-results", "file": "custom.csv", "resume": True},
        )
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"runtime": {"seed": 1}},
        {"runtime": {"matmul_precision": "high"}},
        {"runtime": {"batch_size": 8}},
        {"input": {"bands": "all"}},
        {"input": {"normalization": "minmax"}},
        {"classification": {"knn_k": 7}},
        {"classification": {"linear": {"c_log10_start": -5.0}}},
        {"classification": {"linear": {"refit_train_val": False}}},
        {"classification": {"calibration": {"n_bins_linear": 10}}},
        {"classification": {"bootstrap_samples": 100}},
        {"classification": {"feature_standardize": True}},
        {"model": {"name": "rcf", "kwargs": {"mode": "empirical"}}},
    ],
)
def test_config_hash_changes_with_result_affecting_settings(overrides: dict) -> None:
    assert _hash(_cfg()) != _hash(_cfg(**overrides))


@pytest.mark.parametrize(
    "segmentation", [{"head": "linear"}, {"learning_rate": 0.01}, {"layers": ["blocks.1"]}]
)
def test_segmentation_settings_change_only_segmentation_hashes(segmentation: dict) -> None:
    changed = _cfg(segmentation=segmentation)
    assert _hash(changed) == _hash(_cfg())
    assert _seg_hash(changed) != _seg_hash(_cfg())


def test_lora_settings_change_the_hash_only_when_lora_is_enabled() -> None:
    def vit(**segmentation: object) -> RunConfig:
        return _cfg(model={"name": "timm/vit/vit_base_patch16_224"}, segmentation=segmentation)

    lora = {"lora_rank": 8, "backbone_learning_rate": 1e-4}
    assert _seg_hash(vit(lora_target_modules="blocks")) == _seg_hash(vit())
    assert _seg_hash(vit(**lora)) != _seg_hash(vit())
    assert _seg_hash(vit(**lora, lora_alpha=8.0)) != _seg_hash(vit(**lora))
    assert _seg_hash(vit(**lora, lora_target_modules="blocks")) != _seg_hash(vit(**lora))
    full = {"full_finetune": True, "backbone_learning_rate": 1e-4}
    assert _seg_hash(vit(full_finetune=False)) == _seg_hash(vit())
    assert _seg_hash(vit(**full)) not in {_seg_hash(vit()), _seg_hash(vit(**lora))}
    assert _seg_hash(vit(**full)) != _seg_hash(vit(**(full | {"backbone_learning_rate": 3e-5})))
    assert _seg_hash(vit(**lora, lora_last_blocks=6)) != _seg_hash(vit(**lora))
    assert _seg_hash(vit(**lora, lora_last_blocks=6)) != _seg_hash(vit(**lora, lora_last_blocks=3))


def test_regularization_changes_the_hash_only_when_set() -> None:
    def upernet(**segmentation: object) -> RunConfig:
        return _cfg(segmentation={"head": "upernet", **segmentation})

    assert _seg_hash(upernet(weight_decay=0.0, head_dropout=0.0)) == _seg_hash(upernet())
    assert _seg_hash(upernet(weight_decay=0.05)) != _seg_hash(upernet())
    assert _seg_hash(upernet(head_dropout=0.1)) != _seg_hash(upernet())


def test_neck_changes_the_hash_only_when_enabled() -> None:
    def upernet(**segmentation: object) -> RunConfig:
        return _cfg(segmentation={"head": "upernet", **segmentation})

    assert _seg_hash(upernet(neck="none")) == _seg_hash(upernet())
    assert _seg_hash(upernet(neck="vit")) != _seg_hash(upernet())
    assert _seg_hash(upernet(neck="vit_fine")) != _seg_hash(upernet(neck="vit"))
    # neck_norm counts only when a neck uses it; "none" reproduces pre-option hashes.
    assert _seg_hash(upernet(neck_norm="none")) == _seg_hash(upernet())
    assert _seg_hash(upernet(neck="vit", neck_norm="none")) != _seg_hash(upernet(neck="vit"))


def test_unet_head_has_its_own_hash() -> None:
    def seg(head: str, **segmentation: object) -> RunConfig:
        return _cfg(segmentation={"head": head, **segmentation})

    assert _seg_hash(seg("unet")) not in {_seg_hash(seg("upernet")), _seg_hash(seg("fpn"))}
    assert _seg_hash(seg("unet", neck="vit")) != _seg_hash(seg("upernet", neck="vit"))


def test_upsampler_changes_the_hash_only_when_enabled() -> None:
    def upernet(**segmentation: object) -> RunConfig:
        return _cfg(segmentation={"head": "upernet", "cache_features": False, **segmentation})

    assert _seg_hash(upernet(upsampler="none")) == _seg_hash(upernet())
    assert _seg_hash(upernet(upsampler="anyup")) != _seg_hash(upernet())


def test_early_stopping_patience_changes_the_hash_only_when_set() -> None:
    def upernet(**segmentation: object) -> RunConfig:
        return _cfg(segmentation={"head": "upernet", **segmentation})

    assert _seg_hash(upernet(early_stopping_patience=None)) == _seg_hash(upernet())
    assert _seg_hash(upernet(early_stopping_patience=5)) != _seg_hash(upernet())


def test_amp_changes_the_hash_only_when_off() -> None:
    def upernet(**segmentation: object) -> RunConfig:
        return _cfg(segmentation={"head": "upernet", "cache_dtype": "float32", **segmentation})

    assert _seg_hash(upernet(amp="fp16")) == _seg_hash(upernet())
    assert _seg_hash(upernet(amp="off")) != _seg_hash(upernet())


def test_frozen_probe_hash_ignores_disabled_adapter_targets() -> None:
    config = _cfg(model={"name": "torchgeo/dofa_base"}, datasets=["burn_scars"])
    changed = _cfg(
        model={"name": "torchgeo/dofa_base"},
        datasets=["burn_scars"],
        segmentation={"lora_target_modules": "another.target"},
    )
    assert _hash(config, "burn_scars") == _hash(changed, "burn_scars")


def test_config_hash_includes_resolved_model_target_and_kwargs() -> None:
    custom = _cfg(model={"name": "custom", "target": "example.Model", "kwargs": {"width": 4}})
    wider = _cfg(model={"name": "custom", "target": "example.Model", "kwargs": {"width": 8}})
    other_target = _cfg(model={"name": "custom", "target": "example.Other", "kwargs": {"width": 4}})

    assert _hash(custom) != _hash(wider)
    assert _hash(custom) != _hash(other_target)


def test_config_hash_reflects_dataset_resolved_preset_overrides() -> None:
    config = _cfg(model={"name": "torchgeo/scalemae_large_fmow"})
    assert _hash(config, "m-eurosat") != _hash(config, "forestnet")


@pytest.mark.parametrize(
    ("model", "kwargs", "dataset", "segmentation"),
    [
        (
            "timm/vit/swinv2_large_window12to16_192to256",
            _SWINV2_L_512,
            "loveda",
            {"head": "upernet", "full_finetune": True, "backbone_learning_rate": 1e-5},
        ),
        (
            "timm/vit/swinv2_large_window12to16_192to256",
            _SWINV2_L_512,
            "spacenet7",
            {"head": "unet", "lora_rank": 8, "backbone_learning_rate": 1e-4},
        ),
        (
            "terratorch/prithvi_eo_v2_600",
            {"target_size": None},
            "spacenet2",
            {
                "head": "upernet",
                "neck": "vit",
                "full_finetune": True,
                "backbone_learning_rate": 1e-5,
            },
        ),
        (
            "olmoearth_v1_2_base",
            {},
            "loveda",
            {"head": "unet", "neck": "vit", "lora_rank": 8, "backbone_learning_rate": 1e-4},
        ),
    ],
)
def test_gradient_checkpointing_is_hashed_only_when_set(
    model: str, kwargs: dict, dataset: str, segmentation: dict
) -> None:
    """Checkpointing changes result identity only when enabled."""

    def config(**extra: object) -> RunConfig:
        seg = {"cache_features": False, "epochs": 30, **segmentation, **extra}
        return _cfg(
            model={"name": model, "kwargs": kwargs},
            datasets=[dataset],
            input={"image_size": 512},
            segmentation=seg,
        )

    expected = _hash(config(), dataset)
    assert _hash(config(gradient_checkpointing=False), dataset) == expected
    assert _hash(config(gradient_checkpointing=True), dataset) != expected


@pytest.mark.parametrize("dataset", ["m-eurosat", "burn_scars"])
def test_package_rename_preserves_result_resume(tmp_path: Path, dataset: str) -> None:
    config, preset = resolve_run_config(_cfg(datasets=[dataset], output={"resume": True}), dataset)
    ds_cls = get_bench_dataset_class(dataset)
    stored_preset = preset.model_copy(
        update={"target": preset.target.replace("geo_eval_harness.", "torchgeo_bench.", 1)}
    )
    stored_hash = resume_config_hash(config, stored_preset, task=ds_cls.task)
    assert resume_config_hash(config, preset, task=ds_cls.task) == stored_hash
    method = config.segmentation.method if ds_cls.task == "segmentation" else "knn5"
    metadata = _resume_row(
        config, method=method, metric_name="mIoU" if ds_cls.task == "segmentation" else "accuracy"
    )
    path = tmp_path / "results.csv"
    pd.DataFrame([{**metadata, "model": stored_preset.target, "config_hash": stored_hash}]).to_csv(
        path, index=False
    )
    original = path.read_bytes()
    completed = ResumeState(*load_completed(str(path)))
    plan = plan_dataset_run(config, ds_cls, metadata, completed)
    assert plan.skip_dataset if ds_cls.task == "segmentation" else plan.skip_knn
    assert path.read_bytes() == original


@pytest.mark.parametrize(
    ("selection_protocol", "can_resume"),
    [("final-epoch", False), ("best-validation", True)],
)
def test_segmentation_resume_requires_best_validation_protocol(
    tmp_path: Path, selection_protocol: str, *, can_resume: bool
) -> None:
    dataset = "burn_scars"
    config, preset = resolve_run_config(_cfg(datasets=[dataset], output={"resume": True}), dataset)
    ds_cls = get_bench_dataset_class(dataset)
    metadata = _resume_row(config, method=f"seg-{config.segmentation.head}", metric_name="mIoU")
    protocol_hashes = {
        "final-epoch": _hash_without_epoch_selection(config, preset),
        "best-validation": resume_config_hash(config, preset, task=ds_cls.task),
    }
    assert metadata["config_hash"] == protocol_hashes["best-validation"]
    path = tmp_path / "results.csv"
    row = {**metadata, "config_hash": protocol_hashes[selection_protocol]}
    pd.DataFrame([row]).to_csv(path, index=False)

    completed = ResumeState(*load_completed(str(path)))
    plan = plan_dataset_run(config, ds_cls, metadata, completed)

    assert plan.skip_dataset is can_resume


def test_resume_keys_require_the_requested_metric(tmp_path: Path) -> None:
    path = tmp_path / "results.csv"
    pd.DataFrame(
        [{"dataset": "m-eurosat", "method": "intrinsic_dim", "metric_name": "id_twonn_train"}]
    ).to_csv(path, index=False)
    columns = ("dataset", "method")
    key = ("m-eurosat", "intrinsic_dim")
    completed, metrics = load_completed(str(path), columns)
    assert completed == {key}
    assert metrics["id_twonn_train"] == {key}
    assert metrics.get("id_mle_train", set()) == set()


@pytest.mark.parametrize("cpu_enabled", [False, True])
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_profile_resume_requires_every_enabled_metric(
    tmp_path: Path, *, cpu_enabled: bool, device: str
) -> None:
    config, _ = resolve_run_config(
        _cfg(
            runtime={"device": device},
            output={"resume": True},
            profile={"enabled": True, "cpu_throughput": {"enabled": cpu_enabled}},
        ),
        "m-eurosat",
    )
    expected = {"throughput_samples_per_sec", "latency_ms_per_batch_p50", "params_m", "gflops"}
    if device.startswith("cuda"):
        expected |= {"peak_gpu_mem_gb", "reserved_gpu_mem_gb"}
    if cpu_enabled:
        expected |= {"throughput_samples_per_sec_cpu", "latency_ms_per_batch_p50_cpu"}
    path = tmp_path / "profile.csv"
    metadata = _resume_row(config, method="knn5", metric_name="accuracy")
    rows = [_resume_row(config, method="profile", metric_name=name) for name in sorted(expected)]
    pd.DataFrame(rows).to_csv(path, index=False)
    completed = ResumeState(*load_completed(str(path)))
    dataset = get_bench_dataset_class("m-eurosat")
    assert plan_dataset_run(config, dataset, metadata, completed).skip_profile
    for name in expected:
        partial = ResumeState(
            completed.completed_runs,
            {
                metric: keys
                for metric, keys in completed.completed_metrics.items()
                if metric != name
            },
        )
        assert not plan_dataset_run(config, dataset, metadata, partial).skip_profile


def test_intrinsic_dim_and_profile_hashes_track_their_own_settings_without_changing_base(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def hashes(**overrides: object) -> tuple[str, str, str]:
        resolved, preset = resolve_run_config(_cfg(**overrides), "m-eurosat")
        return (
            resume_config_hash(resolved, preset, task="classification"),
            intrinsic_dim_config_hash(resolved, preset, task="classification"),
            profile_config_hash(resolved, preset, task="classification"),
        )

    base, id_default, prof_cpu = hashes(runtime={"device": "cpu"})
    assert id_default == base

    base_500, id_500, _ = hashes(
        runtime={"device": "cpu"}, intrinsic_dim={"enabled": True, "max_samples": 500}
    )
    assert base_500 == base
    assert id_500 != id_default

    base_none, id_none, _ = hashes(
        runtime={"device": "cpu"}, intrinsic_dim={"enabled": True, "max_samples": None}
    )
    assert base_none == base
    assert id_none not in {id_default, id_500}

    base_timing, _, prof_timing = hashes(
        runtime={"device": "cpu"}, profile={"enabled": True, "n_warmup": 5, "n_measure": 50}
    )
    assert base_timing == base
    assert prof_timing != prof_cpu

    _, _, prof_cpu_tp = hashes(
        runtime={"device": "cpu"},
        profile={"enabled": True, "cpu_throughput": {"enabled": True, "batch_size": 4}},
    )
    assert prof_cpu_tp != prof_cpu

    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("torch.cuda.get_device_name", lambda _device: "GPU-A")
    _, _, prof_gpu_a = hashes(runtime={"device": "cuda:0"})
    monkeypatch.setattr("torch.cuda.get_device_name", lambda _device: "GPU-B")
    _, _, prof_gpu_b = hashes(runtime={"device": "cuda:0"})
    assert len({prof_cpu, prof_gpu_a, prof_gpu_b}) == 3


def test_load_completed_canonicalizes_csv_numbers_and_legacy_columns(tmp_path: Path) -> None:
    path = tmp_path / "results.csv"
    path.write_text(
        "dataset,image_size,metric_name\n"
        "m-eurosat,224.0,accuracy\n"
        "m-eurosat,224,accuracy\n"
        "m-forestnet,,micro_mAP\n"
    )
    completed, metrics = load_completed(str(path), ("dataset", "image_size", "config_hash"))
    assert completed == {("m-eurosat", "224", ""), ("m-forestnet", "", "")}
    assert metrics == {
        "accuracy": {("m-eurosat", "224", "")},
        "micro_mAP": {("m-forestnet", "", "")},
    }


def test_numeric_looking_config_hash_is_read_as_text(tmp_path: Path) -> None:
    config_hash = "36e0288988649564"
    path = str(tmp_path / "results.csv")
    row = {"dataset": "m-eurosat", "config_hash": config_hash}
    append_rows_atomic(path, [row])
    completed, _ = load_completed(path, ("dataset", "config_hash"))
    assert completed == {("m-eurosat", config_hash)}
    assert load_results(tmp_path)["config_hash"].tolist() == [config_hash]
    append_rows_atomic(path, [{**row, "bands": "rgb"}])
    assert pd.read_csv(path, dtype=str)["config_hash"].tolist() == [config_hash, config_hash]


def test_few_shot_hash_ignores_settings_episodes_do_not_use_and_tracks_c() -> None:
    def few_shot_hash(**classification: object) -> str:
        resolved, preset = resolve_run_config(_cfg(classification=classification), "m-eurosat")
        return few_shot_config_hash(resolved, preset, task="classification")

    expected = few_shot_hash()
    assert few_shot_hash(knn_k=7) == expected
    no_refit = {"linear": {"refit_train_val": False}, "calibration": {"temp_scale": True}}
    assert few_shot_hash(**no_refit) == expected
    assert few_shot_hash(few_shot={"shots": [2], "episodes": 3}) == expected
    assert few_shot_hash(few_shot={"c": 0.5}) != expected
    assert _hash(_cfg(classification={"few_shot": {"c": 0.5, "shots": [2]}})) == _hash(_cfg())


def test_few_shot_skips_multilabel_datasets_with_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    config, _ = resolve_run_config(_cfg(classification={"methods": ["few_shot"]}), "m-eurosat")
    multilabel = type("Multilabel", (), {"task": "classification", "multilabel": True})
    metadata = _resume_row(config, method="linear-fewshot", metric_name="micro_mAP")

    with caplog.at_level(logging.WARNING):
        plan = plan_dataset_run(config, multilabel, metadata, ResumeState(set(), {}))

    assert plan.few_shot_episodes == frozenset()
    assert plan.skip_dataset
    assert "single-label datasets only" in caplog.text
