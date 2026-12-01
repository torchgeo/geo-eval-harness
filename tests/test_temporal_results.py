"""Tests for the temporal results writer and its sidecar arrays."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from geo_eval_harness import results
from geo_eval_harness.results import (
    TemporalResult,
    load_results,
    load_temporal_sidecar,
    model_results_path,
    write_temporal_result,
)


def _result(**overrides) -> TemporalResult:
    result = TemporalResult(
        dataset="pastis",
        method="seg-temporal",
        metric_name="mIoU",
        metric_value=0.5,
        feature_dim=768,
        n_train=10,
        n_val=2,
        n_test=3,
        seed=0,
        model="olmoearth",
        name="olmoearth_v1_base",
        normalization="model_native",
        image_size=128,
        interpolation="bilinear",
        partition="default",
        bands="s2",
        num_classes=20,
        config_hash="abc123",
        c_range_start=-4.0,
        c_range_stop=4.0,
        c_range_num=9,
        merge_val=False,
        bootstrap=0,
        decoder="unet",
        epochs="50",
        head_lr="0.001",
        input_config="even",
        temporal_steps="12",
        cloud_mask="none",
        encoder_mode="per_frame",
        aggregator="mean",
        positional_encoding="none",
        decoder_widths="128-256-512",
        label_ratio="1",
    )
    return replace(result, **overrides)


def _write(csv_path: Path, result: TemporalResult, value: int) -> Path:
    return write_temporal_result(
        csv_path,
        result,
        confusion=torch.full((3, 3), value),
        sample_miou=np.array([0.25, float("nan"), value / 10]),
    )


def test_temporal_rows_dedup_by_temporal_axes(tmp_path: Path) -> None:
    csv_path = model_results_path(tmp_path / "temporal", "olmoearth_v1_base")
    _write(csv_path, _result(metric_value=0.5), 1)
    _write(csv_path, _result(aggregator="ltae", metric_value=0.6), 2)
    _write(csv_path, _result(config_hash="def456", metric_value=0.7), 3)

    df = load_results(tmp_path / "temporal")
    assert sorted(zip(df["aggregator"], df["metric_value"], strict=True)) == [
        ("ltae", 0.6),
        ("mean", 0.7),
    ]
    assert len(list((tmp_path / "temporal" / "olmoearth_v1_base").glob("*.npz"))) == 3


def test_temporal_sidecar_round_trips_from_a_loaded_row(tmp_path: Path) -> None:
    csv_path = tmp_path / "temporal" / "olmoearth_v1_base.csv"
    _write(csv_path, _result(), 1)
    rerun = _write(csv_path, _result(config_hash="def456"), 4)
    assert rerun.parent == tmp_path / "temporal" / "olmoearth_v1_base"

    (row,) = load_results(csv_path.parent).to_dict("records")
    sidecar = load_temporal_sidecar(csv_path, row)
    assert sidecar.confusion.dtype == np.int64
    np.testing.assert_array_equal(sidecar.confusion, np.full((3, 3), 4))
    np.testing.assert_array_equal(sidecar.sample_miou, [0.25, np.nan, 0.4])


def test_interrupted_rerun_leaves_the_stored_row_with_its_own_arrays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    csv_path = tmp_path / "temporal" / "olmoearth_v1_base.csv"
    _write(csv_path, _result(), 1)

    def fail(path: str, rows: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(results, "_append_rows_locked", fail)
    with pytest.raises(OSError, match="disk full"):
        _write(csv_path, _result(config_hash="def456"), 4)

    (row,) = load_results(csv_path.parent).to_dict("records")
    assert row["config_hash"] == "abc123"
    np.testing.assert_array_equal(load_temporal_sidecar(csv_path, row).confusion, np.ones((3, 3)))
