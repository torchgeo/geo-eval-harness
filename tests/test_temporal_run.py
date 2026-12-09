"""Run the time-series segmentation protocol end to end through the CLI on a toy series dataset."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from pydantic import ValidationError

from geo_eval_harness.cli import main
from geo_eval_harness.config.presets import resolve_run_config
from geo_eval_harness.config.run import validate_run_config
from geo_eval_harness.config.schema import TemporalConfig
from geo_eval_harness.results import load_temporal_sidecar
from geo_eval_harness.resume import temporal_config_hash
from geo_eval_harness.temporal import runner
from geo_eval_harness.temporal.head_training import PreloadedSplit
from geo_eval_harness.temporal.metrics import pooled_miou
from geo_eval_harness.temporal.runner import head_recipe
from tests.support.numerical import isolated_torch_rng as isolated_torch_rng
from tests.support.temporal import (
    TOY_SERIES,
    TOY_SIZES,
    TOY_VOID,
    ToyConvModel,
    ToyFusedModel,
    ToySeriesDataset,
    reset_counters,
)
from tests.support.temporal import toy_series_dataset as toy_series_dataset

pytestmark = [
    pytest.mark.integration,
    pytest.mark.usefixtures("toy_series_dataset", "isolated_torch_rng"),
]

_CONV = {"name": "toy-conv", "target": "tests.support.temporal.ToyConvModel"}
_FUSED = {"name": "toy-fused", "target": "tests.support.temporal.ToyFusedModel"}


@pytest.fixture(autouse=True)
def _fresh_counters() -> None:
    reset_counters()


@pytest.fixture
def cli_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[[list[str]], None]:
    """Return the CLI entry point with ``tmp_path`` as its offline working directory."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    return main


def _config(tmp_path: Path, model: dict[str, Any], **temporal: Any) -> dict[str, Any]:
    return {
        "model": model,
        "datasets": [TOY_SERIES],
        "input": {"bands": "all", "image_size": None},
        "runtime": {"device": "cpu", "batch_size": 4, "workers": 0, "seed": 7},
        "classification": {"bootstrap_samples": 5},
        "segmentation": {
            "layers": ["conv"],
            "epochs": 3,
            "learning_rate": 0.01,
            "scheduler": "none",
            "batch_size": 4,
            "cache_dtype": "float32",
        },
        "temporal": {
            "input_config": "monthly",
            "decoder": "unet",
            "decoder_widths": [8, 16],
            "embedding_dir": str(tmp_path / "stores"),
            **temporal,
        },
        "output": {"directory": str(tmp_path / "results")},
    }


def _run(cli: Callable[[list[str]], None], tmp_path: Path, config: dict, *flags: str) -> None:
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(config))
    cli(["run", "--config", str(path), *flags])


def _rows(tmp_path: Path, model: str) -> pd.DataFrame:
    return pd.read_csv(tmp_path / "results" / "temporal" / f"{model}.csv")


def test_per_frame_mean_unet_writes_row_and_sidecar_without_void(
    tmp_path: Path, cli_main: Callable[[list[str]], None]
) -> None:
    config = _config(tmp_path, _CONV, aggregator="mean", label_ratio=0.5, warmup_epochs=1)
    config["output"]["epoch_metrics"] = str(tmp_path / "epochs.jsonl")
    _run(cli_main, tmp_path, config)
    csv = tmp_path / "results" / "temporal" / "toy-conv.csv"
    (row,) = pd.read_csv(csv).to_dict("records")
    assert (row["method"], row["metric_name"], row["dataset"]) == (
        "seg-temporal",
        "mIoU",
        TOY_SERIES,
    )
    assert (row["encoder_mode"], row["aggregator"], row["decoder"]) == ("per_frame", "mean", "unet")
    assert (row["input_config"], row["label_ratio"], row["decoder_widths"]) == (
        "monthly",
        0.5,
        "8-16",
    )
    assert (row["n_train"], row["n_val"], row["n_test"]) == (4, TOY_SIZES["val"], TOY_SIZES["test"])
    assert row["feature_dim"] == 4
    assert row["ci_lower"] <= row["metric_value"] <= row["ci_upper"]

    subset = tmp_path / "results" / "temporal" / "label_subsets" / f"{TOY_SERIES}_r0.5_s7.txt"
    assert len(subset.read_text().splitlines()) == 4

    sidecar = load_temporal_sidecar(csv, row)
    assert sidecar.sample_miou.shape == (TOY_SIZES["test"],)
    # Void pixels are neither labels in the confusion nor part of the class average.
    assert sidecar.confusion[TOY_VOID].sum() == 0
    assert row["metric_value"] == pytest.approx(
        pooled_miou(torch.from_numpy(sidecar.confusion)[None], exclude_labels=(TOY_VOID,))
    )

    lines = [json.loads(line) for line in (tmp_path / "epochs.jsonl").read_text().splitlines()]
    assert [line["event"] for line in lines] == ["epoch"] * 3 + ["selected"]
    # One warm-up epoch at half the rate, then the constant rate of scheduler "none".
    assert [line["lr"] for line in lines[:3]] == pytest.approx([0.005, 0.01, 0.01])
    assert {line["config_hash"] for line in lines} == {row["config_hash"]}
    assert lines[-1]["best_val_miou"] == pytest.approx(row["best_val_miou"])


def test_step_budget_row_and_curves_match_with_and_without_preloading(
    tmp_path: Path, cli_main: Callable[[list[str]], None], monkeypatch: pytest.MonkeyPatch
) -> None:
    preloaded: list[int] = []
    real_preload = runner.preload_split

    def counting_preload(*args: Any) -> PreloadedSplit:
        preloaded.append(1)
        return real_preload(*args)

    monkeypatch.setattr(runner, "preload_split", counting_preload)
    rows, curves = [], []
    for name, free in (("lazy", None), ("too-large", 1), ("preloaded", 10**12)):
        monkeypatch.setattr(runner, "_free_device_memory", lambda device, free=free: free)
        config = _config(tmp_path, _CONV, aggregator="mean", train_steps=5, val_every_steps=2)
        config["output"] = {
            "directory": str(tmp_path / name),
            "epoch_metrics": str(tmp_path / name / "epochs.jsonl"),
        }
        _run(cli_main, tmp_path, config)
        (row,) = pd.read_csv(tmp_path / name / "temporal" / "toy-conv.csv").to_dict("records")
        rows.append(row)
        lines = (tmp_path / name / "epochs.jsonl").read_text().splitlines()
        curves.append([json.loads(line) for line in lines])

    assert len(preloaded) == 2  # the training and validation splits of the last run only
    row = rows[0]
    assert row["train_steps"] == 5
    assert np.isnan(row["epochs"])
    sidecar = load_temporal_sidecar(tmp_path / "lazy" / "temporal" / "toy-conv.csv", row)
    assert sidecar.sample_miou.shape == (TOY_SIZES["test"],)
    lines = curves[0]
    assert [line.get("step") for line in lines] == [2, 4, 5, row["best_val_epoch"]]
    assert [line.get("epoch") for line in lines[:3]] == [1, 2, 3]
    assert lines[-1]["best_val_miou"] == pytest.approx(row["best_val_miou"])
    for other, other_curves in zip(rows[1:], curves[1:], strict=True):
        assert other["metric_value"] == row["metric_value"]
        assert other["config_hash"] == row["config_hash"]
        keys = ("step", "train_loss", "val_miou", "lr")
        assert [[c.get(k) for k in keys] for c in other_curves] == [
            [c.get(k) for k in keys] for c in lines
        ]


def test_void_class_replaces_the_ignore_index_of_the_loss(tmp_path: Path) -> None:
    cfg = validate_run_config(_config(tmp_path, _CONV))
    recipe = head_recipe(cfg, ToySeriesDataset)
    assert (recipe.ignore_index, recipe.exclude_labels) == (TOY_VOID, (TOY_VOID,))

    class NoVoid(ToySeriesDataset):
        void_class = None

    class OutOfRangeVoid(ToySeriesDataset):
        void_class = 255

    assert (head_recipe(cfg, NoVoid).ignore_index, head_recipe(cfg, NoVoid).exclude_labels) == (
        255,
        (),
    )
    out_of_range = head_recipe(cfg, OutOfRangeVoid)
    assert (out_of_range.ignore_index, out_of_range.exclude_labels) == (255, ())


def test_resume_skips_stored_row_and_reuses_store_across_aggregators(
    tmp_path: Path, cli_main: Callable[[list[str]], None]
) -> None:
    config = _config(tmp_path, _CONV, aggregator="mean")
    _run(cli_main, tmp_path, config)
    assert ToyConvModel.constructed == 1
    assert ToyConvModel.calls > 0
    csv = tmp_path / "results" / "temporal" / "toy-conv.csv"
    before = csv.read_bytes()

    _run(cli_main, tmp_path, config, "--resume")
    assert csv.read_bytes() == before
    assert ToyConvModel.constructed == 1

    config["temporal"]["aggregator"] = "max"
    _run(cli_main, tmp_path, config, "--resume")
    rows = _rows(tmp_path, "toy-conv")
    assert rows["aggregator"].tolist() == ["mean", "max"]
    assert rows["config_hash"].nunique() == 2
    # The stored embeddings serve the second aggregator; the backbone is never built again.
    assert ToyConvModel.constructed == 1
    assert len(list((tmp_path / "stores").iterdir())) == 2  # one store and its lock


def test_native_fused_encoder_trains_decoder_without_aggregator(
    tmp_path: Path, cli_main: Callable[[list[str]], None]
) -> None:
    _run(
        cli_main,
        tmp_path,
        _config(tmp_path, _FUSED, encoder_mode="native", aggregator="none", decoder="linear"),
    )
    (row,) = _rows(tmp_path, "toy-fused").to_dict("records")
    assert (row["encoder_mode"], row["aggregator"], row["decoder"]) == ("native", "none", "linear")
    assert ToyFusedModel.calls > 0
    assert np.isfinite(row["metric_value"])


def test_raw_bands_stack_baseline(tmp_path: Path, cli_main: Callable[[list[str]], None]) -> None:
    config = _config(tmp_path, {"name": "raw_bands"}, encoder_mode="native", aggregator="stack")
    _run(cli_main, tmp_path, config)
    (row,) = _rows(tmp_path, "raw_bands").to_dict("records")
    assert (row["encoder_mode"], row["aggregator"]) == ("native", "stack")
    assert row["feature_dim"] == 3  # two bands plus validity
    assert row["normalization"] == "identity"


@pytest.mark.parametrize(
    ("model", "temporal", "message"),
    [
        (_FUSED, {"encoder_mode": "native", "aggregator": "mean"}, "fuses time"),
        (
            {"name": "raw_bands"},
            {"encoder_mode": "native", "aggregator": "none"},
            "one map per frame",
        ),
    ],
    ids=["fused-with-aggregator", "per-frame-without-aggregator"],
)
def test_aggregator_must_match_the_stored_time_axis(
    tmp_path: Path,
    cli_main: Callable[[list[str]], None],
    model: dict[str, Any],
    temporal: dict[str, Any],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        _run(cli_main, tmp_path, _config(tmp_path, model, **temporal))


def test_temporal_hash_covers_axes_but_not_the_store_location(tmp_path: Path) -> None:
    def hashed(epochs: int = 3, **temporal: Any) -> str:
        config = _config(tmp_path, _CONV, **temporal)
        config["segmentation"]["epochs"] = epochs
        cfg, preset = resolve_run_config(validate_run_config(config), TOY_SERIES)
        return temporal_config_hash(cfg, preset)

    base = hashed()
    assert hashed(embedding_dir=str(tmp_path / "elsewhere")) == base
    assert hashed(preload="none") == base
    assert hashed(aggregator="max") != base
    assert hashed(label_ratio=0.5) != base
    assert hashed(epochs=9) != base
    steps = hashed(train_steps=500)
    assert steps != base
    # A step budget replaces the epoch budget.
    assert hashed(epochs=9, train_steps=500) == steps
    assert hashed(train_steps=500, val_every_steps=10) != steps


@pytest.mark.parametrize(
    "temporal",
    [
        {"aggregator": "none"},
        {"encoder_mode": "native", "aggregator": "none", "positional_encoding": "seq_index"},
    ],
    ids=["per-frame", "positional-encoding"],
)
def test_schema_limits_aggregator_none(temporal: dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match="aggregator 'none'"):
        TemporalConfig(**temporal)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"datasets": ["toy-series-classification"]}, "segmentation datasets"),
        ({"datasets": ["burn_scars"]}, "no acquisition series"),
        ({"temporal": {"cloud_mask": True}}, "no cloud masks"),
        ({"temporal": {"aggregator": "median"}}, "Unknown temporal aggregator"),
        ({"temporal": {"decoder": "fpn"}}, "Unknown embedding decoder"),
        ({"temporal": {"warmup_epochs": 3}}, "warmup_epochs"),
        ({"temporal": {"val_every_steps": 5}}, "requires temporal.train_steps"),
        ({"temporal": {"train_steps": 5, "val_every_steps": 10}}, "must not exceed"),
        ({"temporal": {"train_steps": 5, "val_every_steps": 5, "warmup_epochs": 1}}, "must be 0"),
        ({"segmentation": {"layers": []}}, "sets no segmentation.layers"),
    ],
)
def test_config_rejects_unusable_temporal_runs(
    tmp_path: Path,
    cli_main: Callable[[list[str]], None],
    capsys: pytest.CaptureFixture[str],
    overrides: dict[str, Any],
    message: str,
) -> None:
    config = _config(tmp_path, _CONV)
    for section, values in overrides.items():
        if isinstance(values, dict):
            config[section] = {**config[section], **values}
        else:
            config[section] = values
    with pytest.raises(SystemExit) as error:
        _run(cli_main, tmp_path, config, "--dry-run")
    assert error.value.code == 2
    assert message in capsys.readouterr().err


def test_native_model_capability_is_checked_at_run_time_not_in_dry_runs(
    tmp_path: Path, cli_main: Callable[[list[str]], None]
) -> None:
    config = _config(tmp_path, _CONV)
    config["temporal"] = {**config["temporal"], "encoder_mode": "native"}
    _run(cli_main, tmp_path, config, "--dry-run")
    with pytest.raises(ValueError, match="does not encode series natively"):
        _run(cli_main, tmp_path, config)


def test_pastis_cloud_masks_attach_pixel_validity(
    geobench_v2_root: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from geo_eval_harness.datasets import pastis
    from geo_eval_harness.datasets.pastis_clouds import PatchSidecar, write_sidecar

    monkeypatch.setattr(pastis, "CLOUD_MASK_ROOT", tmp_path)
    bench = pastis.PASTIS()
    with pytest.raises(FileNotFoundError, match="pastis_cloud_masks"):
        bench.get_series_dataset("val", bands=("b04",), cloud_mask=True)
    with pytest.raises(ValueError, match="S2 bands"):
        bench.get_series_dataset("val", bands=("vv_asc",), cloud_mask=True)

    plain = bench.get_series_dataset("val", bands=("b04",))
    rows = plain.dataset._inner.data_df.read(0)
    dates = [int(d) for d in rows.loc[rows["tortilla:id"] == "s2", "dates"].iloc[0]]
    valid = np.ones((len(dates), 128, 128), dtype=bool)
    valid[1] = False
    empty = np.array([""] * len(dates))
    write_sidecar(
        tmp_path / f"{plain.patch_ids()[0]}.npz",
        PatchSidecar(valid=valid, dates=np.array(dates), scl_item=empty, reason=empty),
    )
    sample = pastis._SeriesDataset(plain.dataset, "s2", tmp_path)[0]
    assert sample.pixel_valid is not None
    assert sample.pixel_valid.shape == (len(dates), 128, 128)
    assert sample.pixel_valid[0].all()
    assert not sample.pixel_valid[1].any()
