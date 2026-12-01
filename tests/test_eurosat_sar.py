"""EuroSAT scene assignments and native Sentinel-1 backscatter."""

from pathlib import Path

import numpy as np
import pytest
import torch
from torchgeo.datasets import EuroSAT, EuroSATSpatial

from geo_eval_harness.datasets import EuroSATSAR, EuroSATSARSpatial
from tests.support.data import geotiff_bytes


def test_paired_eurosat_scenes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    root = EuroSATSAR.data_root()
    for class_name, manifest, vv, vh in (
        ("SeaLake", EuroSAT.split_filenames["train"], -9.125, -17.75),
        ("Forest", EuroSATSpatial.split_filenames["train"], -8.5, -16.25),
    ):
        (root / class_name).mkdir(parents=True)
        stem = f"{class_name}_1"
        pixels = np.array([vv, vh], dtype=np.float32).reshape(2, 1, 1)
        (root / class_name / f"{stem}.tif").write_bytes(geotiff_bytes(pixels))
        (root / manifest).write_text(f"{stem}.jpg\n")

    standard_split = EuroSATSAR().get_dataset("train")
    assert EuroSATSAR().split_labels(standard_split).tolist() == [9]
    standard = standard_split[0]
    spatial = EuroSATSARSpatial().get_dataset("train", bands=("vh", "vv"))[0]
    assert standard["label"].item() == 9
    assert spatial["label"].item() == 1
    torch.testing.assert_close(standard["image"], torch.tensor([[[-9.125]], [[-17.75]]]))
    torch.testing.assert_close(spatial["image"], torch.tensor([[[-16.25]], [[-8.5]]]))


def test_missing_scene_in_split_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    root = EuroSATSAR.data_root()
    root.mkdir(parents=True)
    (root / "eurosat-val.txt").write_text("Forest_123.jpg\n")
    with pytest.raises(FileNotFoundError, match=r"Forest_123\.tif"):
        EuroSATSAR().get_dataset("val")
