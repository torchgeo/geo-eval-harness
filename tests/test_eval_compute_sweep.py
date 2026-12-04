"""Tests for the eval-matched per-dataset compute sweep."""

from pathlib import Path

import pytest

from experiments import run_eval_compute_sweep as eval_sweep


def test_resolve_native_size_handles_treesatai_modalities_and_unknown_dataset() -> None:
    aerial = eval_sweep.select_eval_band_specs("treesatai", "rgb")
    sar = eval_sweep.select_eval_band_specs("treesatai", "vv,vh")
    assert eval_sweep.resolve_native_size("treesatai", aerial) == 304
    assert eval_sweep.resolve_native_size("treesatai", sar) == 6
    assert eval_sweep.band_bucket("rgb", aerial) == "rgb"
    assert eval_sweep.band_bucket("vv,vh", sar) == "sar"
    with pytest.raises(KeyError, match="unknown_ds"):
        eval_sweep.resolve_native_size("unknown_ds", aerial)


def test_resolve_job_preset_preserves_dataset_overrides_and_native_size() -> None:
    universat_job = eval_sweep.EvalComputeJob(
        name="universat_base",
        preset_id="universat_base",
        dataset="m-so2sat",
        eval_bands="all",
        eval_image_size=224,
        native_image_size=32,
        effective_image_size=224,
        eval_res=None,
        do_classification=True,
        seg_heads=(),
    )
    uni_preset = eval_sweep.resolve_job_preset(universat_job)
    assert uni_preset.kwargs["patch_px"] == 7
    assert uni_preset.kwargs["input_res"] == pytest.approx(1.4286)
    assert uni_preset.input.image_size == 224

    olmo_job = eval_sweep.EvalComputeJob(
        name="olmoearth_v1_3_base",
        preset_id="olmoearth_v1_3_base",
        dataset="eurosat",
        eval_bands="all",
        eval_image_size=None,
        native_image_size=64,
        effective_image_size=64,
        eval_res=None,
        do_classification=True,
        seg_heads=(),
    )
    olmo_preset = eval_sweep.resolve_job_preset(olmo_job)
    assert olmo_preset.input.image_size is None

    scalemae_job = eval_sweep.EvalComputeJob(
        name="tgeo_scalemae_large_fmow_cls",
        preset_id="torchgeo/scalemae_large_fmow_cls",
        dataset="m-eurosat",
        eval_bands="rgb",
        eval_image_size=64,
        native_image_size=64,
        effective_image_size=64,
        eval_res=3.5,
        do_classification=True,
        seg_heads=(),
    )
    scale_preset = eval_sweep.resolve_job_preset(scalemae_job)
    assert scale_preset.kwargs["res"] == 3.5
    assert scale_preset.input.image_size == 64


def test_jobs_for_model_csv_groups_frozen_seg_and_skips_finetuned(tmp_path: Path) -> None:
    csv_path = tmp_path / "olmoearth_v1_3_base.csv"
    csv_path.write_text(
        "dataset,bands,image_size,res,method,adaptation\n"
        "eurosat,all,,,knn5,\n"
        "eurosat,all,,,linear,\n"
        "cloudsen12,rgb,224,,seg-unet,frozen\n"
        "cloudsen12,rgb,224,,seg-upernet,\n"
        "cloudsen12,rgb,224,,seg-linear,lora\n"
    )
    jobs = eval_sweep._jobs_for_model_csv(csv_path, "olmoearth_v1_3_base", "olmoearth_v1_3_base")
    assert len(jobs) == 2
    seg_job, cls_job = jobs[0], jobs[1]
    assert (seg_job.dataset, seg_job.effective_image_size, seg_job.do_classification) == (
        "cloudsen12",
        224,
        False,
    )
    assert seg_job.seg_heads == ("unet", "upernet")
    assert (cls_job.dataset, cls_job.eval_image_size, cls_job.effective_image_size) == (
        "eurosat",
        None,
        64,
    )
    assert cls_job.do_classification is True


def test_load_completed_keys_ignores_nonfinite_and_zero_throughput(tmp_path: Path) -> None:
    csv_path = tmp_path / "eval_compute_cost.csv"
    csv_path.write_text(
        "name,dataset,eval_bands,effective_image_size,task,head_type,config_hash,"
        "gflops_total,throughput_samples_per_sec\n"
        "m,eurosat,all,64,classification,,h1,12.5,100.0\n"
        "m,eurosat,rgb,64,classification,,h2,NaN,100.0\n"
        "m,aid,rgb,600,classification,,h3,900.0,0\n"
        "m,cloudsen12,rgb,224,segmentation,unet,h4,50.0,inf\n"
    )
    assert eval_sweep.load_completed_keys(csv_path) == {
        ("m", "eurosat", "all", "64", "classification", "", "h1")
    }
