"""Tests for the segmentation setup columns and their dedup key."""

import csv
import dataclasses
from pathlib import Path

import pandas as pd
import pytest

from geo_eval_harness.config.presets import merge_settings, resolve_run_config
from geo_eval_harness.config.run import RunConfig
from geo_eval_harness.config.schema import SegmentationConfig
from geo_eval_harness.datasets import get_bench_dataset_class
from geo_eval_harness.results import (
    SETUP_COLS,
    EvaluationResult,
    format_setup_value,
    load_results,
    segmentation_setup_columns,
)
from geo_eval_harness.resume import ResumeState, load_completed, plan_dataset_run
from tests.support.runner import _resume_row

ROOT = Path(__file__).resolve().parents[1]
HEADER = [field.name for field in dataclasses.fields(EvaluationResult)]
LBFGS_HEADER = [
    *HEADER,
    "lbfgs_pixels",
    "lbfgs_feature_memory_mib",
    "lbfgs_max_iter",
    "lbfgs_l2",
    "sampled_pixels",
    "encoder_batch_size",
]


@pytest.mark.parametrize(
    ("value", "cell"),
    [
        (None, None),
        (20, "20"),
        (16.0, "16"),
        (0.0, "0"),
        (1e-3, "0.001"),
        (5e-4, "0.0005"),
        (1e-5, "1e-05"),
        ("none", "none"),
    ],
)
def test_format_setup_value(value: object, cell: str | None) -> None:
    assert format_setup_value(value) == cell


def test_format_setup_value_rejects_booleans() -> None:
    with pytest.raises(TypeError):
        format_setup_value(True)


def test_setup_columns_of_a_frozen_probe() -> None:
    columns = segmentation_setup_columns(SegmentationConfig(head="upernet", epochs=20))
    assert list(columns) == list(SETUP_COLS)
    assert columns == {
        "adaptation": "frozen",
        "decoder": "upernet",
        "neck": "none",
        "upsampler": "none",
        "epochs": "20",
        "head_lr": "0.001",
        "backbone_lr": None,
        "weight_decay": "0",
        "head_dropout": "0",
        "lora_rank": None,
        "lora_alpha": None,
        "lora_last_blocks": None,
        "class_weights": "none",
        "selection_metric": "val_miou",
        "early_stopping_patience": None,
    }


def test_setup_columns_of_lora_full_and_pyramid_variants() -> None:
    lora = segmentation_setup_columns(
        SegmentationConfig(
            head="upernet",
            neck="vit",
            lora_rank=8,
            backbone_learning_rate=5e-4,
            lora_last_blocks=6,
            weight_decay=0.05,
            head_dropout=0.1,
            early_stopping_patience=3,
        )
    )
    assert (lora["adaptation"], lora["neck"], lora["backbone_lr"]) == ("lora", "vit", "0.0005")
    assert (lora["lora_rank"], lora["lora_alpha"], lora["lora_last_blocks"]) == ("8", "16", "6")
    assert (lora["weight_decay"], lora["head_dropout"]) == ("0.05", "0.1")
    assert lora["early_stopping_patience"] == "3"

    full = segmentation_setup_columns(
        SegmentationConfig(
            head="upernet",
            upsampler="anyup",
            cache_features=False,
            full_finetune=True,
            backbone_learning_rate=1e-5,
        )
    )
    assert (full["adaptation"], full["upsampler"], full["backbone_lr"]) == (
        "full",
        "anyup",
        "1e-05",
    )
    assert full["lora_rank"] is None
    assert full["lora_alpha"] is None

    unet = segmentation_setup_columns(SegmentationConfig(head="unet", neck="vit"))
    assert (unet["decoder"], unet["neck"]) == ("unet", "vit")


def test_method_is_seg_head_for_every_setup() -> None:
    lora = SegmentationConfig(head="upernet", neck="vit", lora_rank=8, backbone_learning_rate=1e-4)
    assert lora.method == "seg-upernet"


def _seg_row(**overrides: object) -> dict[str, object]:
    row = EvaluationResult(
        dataset="burn_scars",
        method="seg-upernet",
        metric_name="mIoU",
        metric_value=0.5,
        feature_dim=768,
        n_train=1,
        n_val=1,
        n_test=1,
        seed=0,
        model="timm/vit_base",
        name="vit_base",
        normalization="dataset",
        image_size=224,
        interpolation="bilinear",
        partition="default",
        bands="rgb",
        num_classes=2,
        config_hash="abc",
        c_range_start=-6.0,
        c_range_stop=4.0,
        c_range_num=40,
        merge_val=False,
        bootstrap=200,
    ).to_row()
    row.update(
        segmentation_setup_columns(
            SegmentationConfig(head="upernet", epochs=20, lora_rank=8, backbone_learning_rate=1e-4)
        )
    )
    row.update(overrides)
    return row


@pytest.mark.parametrize(
    ("column", "other"),
    [("epochs", "50"), ("backbone_lr", "0.0005"), ("adaptation", "full"), ("neck", "vit")],
)
def test_dedup_keeps_rows_that_differ_only_in_a_setup_column(
    tmp_path: Path, column: str, other: str
) -> None:
    rows = [_seg_row(config_hash="a"), _seg_row(config_hash="b", **{column: other})]
    pd.DataFrame(rows).to_csv(tmp_path / "a.csv", index=False)
    assert len(load_results(tmp_path)) == 2


def test_dedup_keeps_distinct_lbfgs_fits(tmp_path: Path) -> None:
    rows = [
        _seg_row(
            method="seg-linear-lbfgs-fused",
            decoder="linear_lbfgs",
            config_hash=key,
            metric_value=value,
        )
        for key, value in [("a", 0.4), ("b", 0.5), ("a", 0.6)]
    ]
    pd.DataFrame(rows).to_csv(tmp_path / "a.csv", index=False)
    assert load_results(tmp_path)["metric_value"].tolist() == [0.5, 0.6]


def test_dedup_compares_numeric_setup_cells_by_value(tmp_path: Path) -> None:
    rows = [
        _seg_row(config_hash="a", head_lr="1e-3", backbone_lr="0.0001", metric_value=0.4),
        _seg_row(config_hash="b", head_lr="0.001", backbone_lr="1e-04", metric_value=0.6),
    ]
    pd.DataFrame(rows).to_csv(tmp_path / "a.csv", index=False)
    df = load_results(tmp_path)
    assert len(df) == 1
    assert df["metric_value"].iloc[0] == pytest.approx(0.6)


def test_classification_rows_leave_setup_columns_empty(tmp_path: Path) -> None:
    row = _seg_row(method="knn5", metric_name="accuracy")
    row.update(dict.fromkeys(SETUP_COLS))
    pd.DataFrame([row]).to_csv(tmp_path / "a.csv", index=False)
    text = (tmp_path / "a.csv").read_text().splitlines()
    cells = dict(zip(text[0].split(","), text[1].split(","), strict=True))
    assert all(cells[col] == "" for col in SETUP_COLS)
    assert len(load_results(tmp_path)) == 1


def _seg_cfg(**segmentation: object) -> RunConfig:
    return RunConfig.model_validate(
        merge_settings(
            {"model": {"name": "rcf"}, "datasets": ["burn_scars"], "output": {"resume": True}},
            {"segmentation": {"head": "upernet", **segmentation}},
        )
    )


def test_resume_skips_a_stored_row_of_the_same_setup_only(tmp_path: Path) -> None:
    stored_cfg = _seg_cfg(epochs=20)
    resolved, _ = resolve_run_config(stored_cfg, "burn_scars")
    row = _resume_row(stored_cfg, method=resolved.segmentation.method, metric_name="mIoU")
    row.update(segmentation_setup_columns(resolved.segmentation))
    path = tmp_path / "results.csv"
    pd.DataFrame([row]).to_csv(path, index=False)
    completed = ResumeState(*load_completed(str(path)))
    ds_cls = get_bench_dataset_class("burn_scars")

    assert plan_dataset_run(resolved, ds_cls, row, completed).skip_dataset
    other_cfg = _seg_cfg(epochs=50)
    other, _ = resolve_run_config(other_cfg, "burn_scars")
    other_meta = _resume_row(other_cfg, method=other.segmentation.method, metric_name="mIoU")
    assert other.segmentation.method == resolved.segmentation.method
    assert not plan_dataset_run(other, ds_cls, other_meta, completed).skip_dataset


def test_committed_results_match_the_result_header() -> None:
    """Only files with sampled-pixel probes can extend the shared result header."""
    paths = sorted((ROOT / "results" / "models").glob("*.csv"))
    assert paths
    for path in paths:
        with path.open(newline="") as fh:
            reader = csv.reader(fh)
            header = next(reader)
            if header != HEADER:
                assert header == LBFGS_HEADER, path.name
                assert any(row[HEADER.index("decoder")] == "linear_lbfgs" for row in reader), (
                    path.name
                )
