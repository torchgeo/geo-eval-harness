"""EuroSAT scene assignments and native Sentinel-1 backscatter."""

import zipfile
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch
from torchgeo.datasets import EuroSAT, EuroSATSpatial

from geo_eval_harness import download, hub
from geo_eval_harness.datasets.eurosat_sar import EuroSATSAR, EuroSATSARSpatial
from tests.support.data import geotiff_bytes


def test_download_and_load_paired_eurosat_scenes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "data" / "eurosat-sar"
    root.mkdir(parents=True)
    archive_path = root / "EuroSAT-SAR.zip"
    polarizations = np.array([-9.125, -17.75], dtype=np.float32)
    with zipfile.ZipFile(archive_path, "w") as archive:
        for offset, (split, spatial_split, class_name) in enumerate(
            [("train", "test", "SeaLake"), ("val", "train", "Forest"), ("test", "val", "SeaLake")]
        ):
            stem = f"{class_name}_{offset}"
            pixels = np.broadcast_to((polarizations + offset)[:, None, None], (2, 4, 4))
            archive.writestr(f"EuroSAT-SAR/{class_name}/{stem}.tif", geotiff_bytes(pixels))
            (tmp_path / EuroSAT.split_filenames[split]).write_text(f"{stem}.jpg\n")
            (tmp_path / EuroSATSpatial.split_filenames[spatial_split]).write_text(f"{stem}.jpg\n")

    monkeypatch.setattr(EuroSAT, "url", f"{tmp_path.as_uri()}/")
    for dataset_cls in (EuroSAT, EuroSATSpatial):
        hashes = {
            split: hub.sha256_file(tmp_path / filename)
            for split, filename in dataset_cls.split_filenames.items()
        }
        monkeypatch.setattr(dataset_cls, "split_sha256s", hashes)
    checksums = {archive_path.name: hub.sha256_file(archive_path)}
    monkeypatch.setattr(download, "load_checksums", lambda _: checksums)
    with mock.patch.object(hub, "snapshot_download"):
        download.download_eurosat_sar(root.parent)

    bench = EuroSATSAR()
    train = bench.get_dataset("train")[0]
    assert train["image"].shape == (2, 4, 4)
    torch.testing.assert_close(train["image"][:, 0, 0], torch.from_numpy(polarizations))
    assert train["label"].item() == 9
    val = bench.get_dataset("val", bands=("vh",))[0]
    assert val["label"].item() == 1
    assert val["image"].shape == (1, 4, 4)
    assert val["image"][0, 0, 0].item() == polarizations[1] + 1
    test = bench.get_dataset(
        "test", bands=("vh", "vv"), transform=lambda sample: {**sample, "first": sample["image"][0]}
    )[0]
    torch.testing.assert_close(test["image"][:, 0, 0], torch.tensor([-15.75, -7.125]))
    assert test["first"][0, 0].item() == -15.75

    spatial = EuroSATSARSpatial()
    for split, expected_offset in [("train", 1), ("val", 2), ("test", 0)]:
        sample = spatial.get_dataset(split)[0]
        torch.testing.assert_close(
            sample["image"][:, 0, 0], torch.from_numpy(polarizations + expected_offset)
        )


def test_missing_scene_in_split_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    root = EuroSATSAR.data_root()
    root.mkdir(parents=True)
    (root / "eurosat-val.txt").write_text("Forest_123.jpg\n")
    with pytest.raises(FileNotFoundError, match=r"Forest_123\.tif"):
        EuroSATSAR().get_dataset("val")
