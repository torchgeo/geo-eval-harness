"""Acquisition series of PLANTEUR and Kuro Siwo on the temporal series contract."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from geo_eval_harness.cli import main
from geo_eval_harness.datasets.kuro_siwo import KuroSiwo
from geo_eval_harness.datasets.planteur import PLANTEUR, PLANTEURLOIOMayotte
from geo_eval_harness.temporal import COMPOSITORS, TemporalSeries

#: Middle day of each month of a non-leap year.
MID_MONTH_DOY = [16, 46, 75, 106, 136, 167, 197, 228, 259, 289, 320, 350]


@pytest.fixture
def small_planteur(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Write converted 4x4 PLANTEUR arrays whose values encode patch, month, and channel."""
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "data" / "planteur"
    root.mkdir(parents=True)
    months = np.arange(12)[None, :, None, None, None]
    patches = np.arange(2)[:, None, None, None, None]
    s2 = 1000 * np.arange(12)[None, None, :, None, None] + 10 * months + patches
    s1 = np.arange(2)[None, None, :, None, None] - 20.0 + 0.1 * months + patches
    for split in ("train", "val", "test"):
        np.save(root / f"{split}_s2.npy", np.broadcast_to(s2, (2, 12, 12, 4, 4)).astype(np.uint16))
        np.save(root / f"{split}_s1.npy", np.broadcast_to(s1, (2, 12, 2, 4, 4)).astype(np.float32))
        mask = np.zeros((2, 4, 4), dtype=np.uint8)
        mask[:, :, 2:] = 255
        np.save(root / f"{split}_mask.npy", mask)
    with (root / "metadata.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("id_patch", "split", "island", "lon", "lat"))
        writer.writerows(
            (2 * i + p, split, "x", 0, 0)
            for i, split in enumerate(("train", "val", "test"))
            for p in range(2)
        )
    folds = {"train": [3, 0], "val": [2], "test": [5]}
    (root / "loio.json").write_text(json.dumps({"folds": {"Mayotte": folds}}))


@pytest.mark.usefixtures("small_planteur")
@pytest.mark.parametrize("bench_class", [PLANTEUR, PLANTEURLOIOMayotte])
def test_planteur_series_holds_twelve_mid_month_frames(bench_class: type[PLANTEUR]) -> None:
    bench = bench_class()
    bands = ("vv", "b04", "b02")
    series = bench.get_series_dataset("train", bands=bands)
    sample = series[1]
    assert isinstance(sample, TemporalSeries)
    assert sample.frames.shape == (12, 3, 4, 4)
    assert sample.doy.tolist() == MID_MONTH_DOY
    assert sample.year.tolist() == [2019] * 12
    assert sample.frame_valid.all()
    assert sample.pixel_valid is None
    assert sample.mask[0].tolist() == [0, 0, 255, 255]
    for steps in (1, 5, 12):
        legacy = bench.get_dataset("train", bands=bands, time_steps=steps)[1]["image"]
        even = COMPOSITORS.build("even", steps=steps)(sample).frames
        assert torch.equal(even[0] if steps == 1 else even, legacy)
    assert torch.equal(COMPOSITORS.build("monthly")(sample).frames, sample.frames)
    with pytest.raises(ValueError, match="no cloud masks"):
        bench.get_series_dataset("train", cloud_mask=True)


def test_kuro_siwo_series_numbers_pre_and_post_event_frames(geobench_v2_root: str) -> None:
    bench = KuroSiwo()
    series = bench.get_series_dataset("train")
    sample = series[0]
    assert isinstance(sample, TemporalSeries)
    assert sample.frames.shape == (3, 3, 224, 224)
    assert sample.doy.tolist() == [1, 2, 3]
    flood_date = series.dataset._inner.data_df["flood_date"].iloc[0]
    assert sample.year.tolist() == [flood_date.year] * 3
    assert sample.frame_valid.all()
    assert sample.pixel_valid is None
    # The DEM is static, so every frame carries the same last channel.
    assert torch.equal(sample.frames[0, -1], sample.frames[2, -1])
    legacy = bench.get_dataset("train")[0]
    assert torch.equal(sample.frames[-1], legacy["image"])
    assert torch.equal(sample.mask, legacy["mask"])
    with pytest.raises(ValueError, match="SAR band"):
        bench.get_series_dataset("train", bands=("dem",))


@pytest.mark.parametrize("dataset", ["planteur", "planteur_loio_reunion", "kuro_siwo"])
def test_dry_run_accepts_series_datasets(
    dataset: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    config = {
        "model": {"name": "raw_bands"},
        "datasets": [dataset],
        "input": {"bands": "all"},
        "temporal": {
            "input_config": "even",
            "steps": 3,
            "encoder_mode": "native",
            "aggregator": "stack",
        },
    }
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(config))
    main(["run", "--config", str(path), "--dry-run"])


def test_date_encoding_is_rejected_for_series_without_dates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    config = {
        "model": {"name": "raw_bands"},
        "datasets": ["kuro_siwo"],
        "input": {"bands": "all"},
        "temporal": {
            "input_config": "every_acquisition",
            "encoder_mode": "native",
            "aggregator": "ltae",
            "positional_encoding": "sinusoidal_doy",
        },
    }
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(SystemExit):
        main(["run", "--config", str(path), "--dry-run"])
    assert "has no acquisition dates" in capsys.readouterr().err
