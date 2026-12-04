"""BioMassters series on a synthetic release-format fixture and an offline regression run."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import rasterio
import torch
import yaml
from rasterio.transform import from_origin

from geo_eval_harness.cli import main
from geo_eval_harness.datasets import loading
from geo_eval_harness.datasets.biomassters import (
    CHIP_SIZE,
    VAL_INDEX_FILE,
    BioMassters,
    month_doy,
)
from geo_eval_harness.results import load_temporal_regression_sidecar
from geo_eval_harness.temporal.metrics import per_sample_rmse
from tests.support.numerical import isolated_torch_rng as isolated_torch_rng
from tests.support.temporal import reset_counters

_TRAIN = ["chip0001", "chip0002", "chip0003"]
_TEST = ["chip0101", "chip0102"]
_PRESENT_MONTHS = (0, 1, 2)
#: The first training chip has no S2 file in month 1.
_MISSING_S2 = ("chip0001", 1)
_TARGET_NODATA = -1.0


def _write(path: Path, array: np.ndarray, dtype: str, nodata: float | None = None) -> None:
    profile = {
        "driver": "GTiff",
        "height": CHIP_SIZE,
        "width": CHIP_SIZE,
        "count": array.shape[0],
        "dtype": dtype,
        "compress": "deflate",
        "crs": "EPSG:32635",
        "transform": from_origin(500000, 7000000, 10, 10),
    }
    if nodata is not None:
        profile["nodata"] = nodata
    with rasterio.open(path, "w", **profile) as destination:
        destination.write(array.astype(dtype))


def _write_chip(root: Path, split: str, chip: str, level: float) -> None:
    """Write one chip: S2 reflectance and S1 backscatter rise with ``level`` and so does biomass."""
    columns = np.broadcast_to(np.arange(CHIP_SIZE), (CHIP_SIZE, CHIP_SIZE))
    forest = (columns >= CHIP_SIZE // 2).astype(np.float32)
    features = root / f"{split}_features"
    for month in _PRESENT_MONTHS:
        s2 = np.empty((11, CHIP_SIZE, CHIP_SIZE), dtype=np.float32)
        s2[:10] = (1000 + 1000 * level * forest + 10 * np.arange(10)[:, None, None]).astype(
            np.float32
        )
        clp = np.full((CHIP_SIZE, CHIP_SIZE), 10.0)
        if month == 0:
            clp[:, :64] = 80.0
            clp[:8, :8] = 255.0
        s2[10] = clp
        if (chip, month) != _MISSING_S2:
            _write(features / f"{chip}_S2_{month:02d}.tif", s2, "uint16")
        s1 = np.stack(
            [-10 - forest * level, -17 - forest * level, -11 + 0 * forest, -18 + 0 * forest]
        )
        if month == 2:
            s1[:, -4:, -4:] = -9999.0
        _write(features / f"{chip}_S1_{month:02d}.tif", s1.astype(np.float32), "float32")
    target = (50 + 100 * level * forest).astype(np.float32)
    target[:8] = _TARGET_NODATA
    _write(root / f"{split}_agbm" / f"{chip}_agbm.tif", target[None], "float32", _TARGET_NODATA)


@pytest.fixture
def biomassters_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Write the fixture under ``<tmp_path>/data/biomassters`` and run from ``tmp_path``."""
    root = tmp_path / "data" / "biomassters"
    for split in ("train", "test"):
        (root / f"{split}_features").mkdir(parents=True)
        (root / f"{split}_agbm").mkdir()
    for index, chip in enumerate(_TRAIN):
        _write_chip(root, "train", chip, level=index / 2)
    for index, chip in enumerate(_TEST):
        _write_chip(root, "test", chip, level=0.25 + index / 2)
    monkeypatch.chdir(tmp_path)
    return root


def test_validation_split_is_a_fixed_recorded_tenth_of_train(biomassters_root: Path) -> None:
    bench = BioMassters()
    val = bench.split_chips("val")
    train = bench.split_chips("train")
    assert len(val) == 1
    assert sorted(train + val) == _TRAIN
    assert bench.split_chips("test") == _TEST
    recorded = (biomassters_root / VAL_INDEX_FILE).read_text().splitlines()
    assert [_TRAIN[int(i)] for i in recorded] == val
    assert BioMassters().split_chips("val") == val

    (biomassters_root / VAL_INDEX_FILE).write_text("2\n" if recorded != ["2"] else "0\n")
    with pytest.raises(ValueError, match="training chips changed"):
        BioMassters().split_chips("val")


def test_series_shapes_missing_months_and_nodata(biomassters_root: Path) -> None:
    bands = ("b04", "vv_asc", "b08")
    series = BioMassters().get_series_dataset("train", bands=bands)
    chips = BioMassters().split_chips("train")
    sample = series[chips.index(_MISSING_S2[0])]

    assert sample.frames.shape == (12, len(bands), CHIP_SIZE, CHIP_SIZE)
    assert sample.pixel_valid is None
    assert sample.year.tolist() == [0] * 12
    assert sample.doy[0] == month_doy(0) == 259  # September 16
    assert sample.doy[4] == month_doy(4) == 16  # January 16
    # Month 1 lacks its S2 file and months 3-11 have no files at all.
    assert sample.frame_valid.tolist() == [True, False, True] + [False] * 9
    assert not sample.frames[~sample.frame_valid].any()
    # Channels follow the requested band order; CLP is never a channel.
    assert sample.frames[0, 0, 100, 0] == 1000 + 10 * 2
    assert sample.frames[0, 2, 100, 0] == 1000 + 10 * 6
    assert sample.frames[0, 1, 100, 0] == -10
    # No-data pixels of a valid frame are zero: CLP 255 for S2, -9999 for S1.
    assert not sample.frames[0, [0, 2], :8, :8].any()
    assert sample.frames[0, 1, :8, :8].eq(-10).all()
    assert not sample.frames[2, 1, -4:, -4:].any()

    assert sample.mask.dtype == torch.float32
    assert sample.mask.shape == (CHIP_SIZE, CHIP_SIZE)
    assert sample.mask[:8].isnan().all()
    assert sample.mask[8:].isfinite().all()

    s1_only = BioMassters().get_series_dataset("train", bands=("vh_desc",))
    assert s1_only[chips.index(_MISSING_S2[0])].frame_valid[:3].all()


def test_cloud_mask_marks_cloudy_nodata_and_missing_pixels(biomassters_root: Path) -> None:
    bench = BioMassters()
    with pytest.raises(ValueError, match="select S2 bands"):
        bench.get_series_dataset("test", bands=("vv_asc",), cloud_mask=True)
    sample = bench.get_series_dataset("test", bands=("b04", "vv_asc"), cloud_mask=True)[0]
    assert sample.pixel_valid is not None
    assert sample.pixel_valid.shape == (12, CHIP_SIZE, CHIP_SIZE)
    month0 = sample.pixel_valid[0]
    assert not month0[:, :64].any()  # CLP 80 > 40
    assert month0[8:, 64:].all()
    assert sample.pixel_valid[1].all()
    assert not sample.pixel_valid[2, -4:, -4:].any()  # S1 no data
    assert sample.pixel_valid[2, :-4].all()
    assert not sample.pixel_valid[3:].any()


def test_unknown_cloud_probability_values_are_rejected(biomassters_root: Path) -> None:
    path = biomassters_root / "test_features" / f"{_TEST[0]}_S2_01.tif"
    with rasterio.open(path) as source:
        s2 = source.read()
    s2[10, 0, 0] = 200
    _write(path, s2, "uint16")
    with pytest.raises(ValueError, match="CLP values outside"):
        BioMassters().get_series_dataset("test", bands=("b04",))[0]


def test_image_runs_are_rejected() -> None:
    with pytest.raises(ValueError, match="temporal section"):
        BioMassters().get_dataset("train")


@pytest.fixture
def registered_biomassters(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(
        loading._REGISTRY_SPEC,
        "biomassters",
        loading.DatasetEntry("biomassters", "BioMassters", "regression", "biomassters"),  # type: ignore[arg-type]
    )


def _config(tmp_path: Path) -> dict[str, Any]:
    return {
        "model": {"name": "toy-conv", "target": "tests.support.temporal.ToyConvModel"},
        "datasets": ["biomassters"],
        "input": {"bands": ["b04", "b08", "vv_asc"], "image_size": 32},
        "runtime": {"device": "cpu", "batch_size": 2, "workers": 0, "seed": 7},
        "classification": {"bootstrap_samples": 5},
        "segmentation": {
            "layers": ["conv"],
            "epochs": 3,
            "learning_rate": 0.01,
            "scheduler": "none",
            "batch_size": 2,
            "cache_dtype": "float32",
        },
        "temporal": {
            "input_config": "every_acquisition",
            "aggregator": "mean",
            "decoder": "linear",
            "embedding_dir": str(tmp_path / "stores"),
        },
        "output": {"directory": str(tmp_path / "results")},
    }


@pytest.mark.integration
@pytest.mark.usefixtures("registered_biomassters", "isolated_torch_rng")
def test_offline_run_writes_rmse_rows_and_sidecars(
    biomassters_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    reset_counters()
    config = tmp_path / "run.yaml"
    settings = _config(tmp_path)
    settings["output"]["epoch_metrics"] = str(tmp_path / "epochs.jsonl")
    config.write_text(yaml.safe_dump(settings))
    run: Callable[..., None] = main
    run(["run", "--config", str(config)])

    csv = tmp_path / "results" / "temporal" / "toy-conv.csv"
    rows = pd.read_csv(csv).to_dict("records")
    assert [row["metric_name"] for row in rows] == ["RMSE", "RMSE_pooled"]
    for row in rows:
        assert (row["dataset"], row["method"], row["num_classes"]) == (
            "biomassters",
            "reg-temporal",
            1,
        )
        assert (row["n_train"], row["n_val"], row["n_test"]) == (2, 1, 2)
        assert row["selection_metric"] == "val_rmse"
        assert np.isnan(row["best_val_miou"])
        assert 0 < row["metric_value"] < 200
        assert row["ci_lower"] <= row["ci_upper"]

    headline, pooled = rows
    sidecar = load_temporal_regression_sidecar(csv, headline)
    assert sidecar.sample_rmse.shape == sidecar.sample_pixels.shape == (2,)
    # Rows 0-7 of each target are no data, which the nearest resize to 32 keeps as one row.
    assert sidecar.sample_pixels.tolist() == [31 * 32] * 2
    lines = [json.loads(line) for line in (tmp_path / "epochs.jsonl").read_text().splitlines()]
    assert [line["event"] for line in lines] == ["epoch"] * 3 + ["selected"]
    assert {line["method"] for line in lines} == {"reg-temporal"}
    assert "val_miou" not in lines[0]
    best = lines[headline["best_val_epoch"] - 1]["val_rmse"]
    assert lines[-1]["best_val_rmse"] == best == min(line["val_rmse"] for line in lines[:3])
    (manifest,) = (tmp_path / "stores").glob("*/manifest.json")
    splits = json.loads(manifest.read_text())["splits"]
    assert {split["mask_dtype"] for split in splits.values()} == {"float32"}
    assert headline["metric_value"] == pytest.approx(
        per_sample_rmse(
            torch.from_numpy(sidecar.sample_rmse**2 * sidecar.sample_pixels),
            torch.from_numpy(sidecar.sample_pixels),
        )
    )
    pooled_sidecar = load_temporal_regression_sidecar(csv, pooled)
    np.testing.assert_array_equal(pooled_sidecar.sample_rmse, sidecar.sample_rmse)
    expected_pooled = np.sqrt(
        (sidecar.sample_rmse**2 * sidecar.sample_pixels).sum() / sidecar.sample_pixels.sum()
    )
    assert pooled["metric_value"] == pytest.approx(expected_pooled)

    run(["run", "--config", str(config), "--resume"])
    assert len(pd.read_csv(csv)) == 2
