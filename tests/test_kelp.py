"""Kelp canopy segmentation: split files, band and period selection, and the hand-labeled test."""

import pickle
import shutil
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch

from geo_eval_harness import download, geography, hub
from geo_eval_harness.datasets import get_datasets
from geo_eval_harness.datasets.kelp import KelpNewCoasts, KelpNewCoastsNAIP, KelpSameCoast
from geo_eval_harness.errors import MissingDatasetError

FILES = {"train": 3, "val": 2, "test_same_coast": 2, "test_new_coasts": 4}
#: A value in each split's pixels, so a sample shows which file it came from.
OFFSET = {"train": 0, "val": 100, "test_same_coast": 200, "test_new_coasts": 300}
#: How many of the 8 mask rows are kelp in each split, so a mask shows its file too.
KELP_ROWS = {"train": 1, "val": 2, "test_same_coast": 3, "test_new_coasts": 4}
NAIP_WINDOWS = [1, 3]


def _pixel(split: str, window: int, period: int, band: int) -> int:
    return 1000 * period + 10 * band + window + OFFSET[split]


@pytest.fixture(autouse=True)
def kelp_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Write small files in the packaged layout, with 8 px windows, and work beside them."""
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "data" / "kelp"
    root.mkdir(parents=True)
    rows = ["split,window,coast,lon,lat"]
    for split, size in FILES.items():
        images = np.zeros((size, 3, 12, 8, 8), np.uint16)
        for window, period, band in np.ndindex(size, 3, 12):
            images[window, period, band] = _pixel(split, window, period, band)
        masks = np.full((size, 8, 8), 255, np.uint8)
        masks[:, :6] = 0
        masks[:, : KELP_ROWS[split]] = 1
        np.save(root / f"{split}_s2.npy", images)
        np.save(root / f"{split}_mask.npy", masks)
        rows += [f"{split},{window},{split},{-120 + window},34.4" for window in range(size)]
    naip = np.full((FILES["test_new_coasts"], 8, 8), 255, np.uint8)
    for window in NAIP_WINDOWS:
        naip[window, :3, :3] = window == NAIP_WINDOWS[0]
    np.save(root / "test_new_coasts_naip_mask.npy", naip)
    (root / "windows.csv").write_text("\n".join(rows) + "\n")
    return root


@pytest.mark.parametrize(
    ("bench", "test_file"),
    [(KelpSameCoast, "test_same_coast"), (KelpNewCoasts, "test_new_coasts")],
)
def test_each_split_reads_its_own_files(bench: type[KelpSameCoast], test_file: str) -> None:
    for split, file in (("train", "train"), ("val", "val"), ("test", test_file)):
        dataset = bench().get_dataset(split, bands=("b02",))
        assert len(dataset) == FILES[file]
        for window in range(len(dataset)):
            sample = dataset[window]
            assert sample["image"].dtype == torch.float32
            assert sample["image"].shape == (1, 8, 8)
            assert sample["image"][0, 0, 0] == _pixel(file, window, 0, 0)
            assert sample["mask"].dtype == torch.int64
            kelp = KELP_ROWS[file]
            assert sample["mask"][:, 0].tolist() == [1] * kelp + [0] * (6 - kelp) + [255] * 2


def test_bands_come_in_the_requested_order() -> None:
    names = [band.name for band in KelpSameCoast.bands]
    request = ("b11", "b02", "b08")
    image = KelpSameCoast().get_dataset("val", bands=request)[1]["image"]
    expected = [float(_pixel("val", 1, 0, names.index(name))) for name in request]
    assert image[:, 0, 0].tolist() == expected
    assert KelpSameCoast().get_dataset("val")[0]["image"].shape == (12, 8, 8)


def test_time_steps_select_evenly_spaced_periods() -> None:
    for steps, periods in ((2, [0, 1]), (3, [0, 1, 2])):
        image = KelpSameCoast().get_dataset("train", bands=("b03",), time_steps=steps)[2]["image"]
        assert image.shape == (steps, 1, 8, 8)
        assert image[:, 0, 0, 0].tolist() == [float(_pixel("train", 2, p, 1)) for p in periods]
    with pytest.raises(ValueError, match="between 1 and 3"):
        KelpSameCoast().get_dataset("train", time_steps=4)


def test_naip_split_keeps_only_labeled_windows_with_their_own_images() -> None:
    dataset = KelpNewCoastsNAIP().get_dataset("test", bands=("b02",))
    assert len(dataset) == len(NAIP_WINDOWS)
    for index, window in enumerate(NAIP_WINDOWS):
        sample = dataset[index]
        assert sample["image"][0, 0, 0] == _pixel("test_new_coasts", window, 0, 0)
        labeled = sample["mask"] != 255
        assert int(labeled.sum()) == 9
        assert sample["mask"][labeled].unique().tolist() == [int(window == NAIP_WINDOWS[0])]
    # Train and val labels are Kelpwatch's, the same as for the other two test sets.
    for split in ("train", "val"):
        mine = KelpNewCoastsNAIP().get_dataset(split)
        theirs = KelpSameCoast().get_dataset(split)
        assert len(mine) == len(theirs)
        torch.testing.assert_close(mine[0]["mask"], theirs[0]["mask"])


def test_pickled_split_reopens_its_arrays() -> None:
    dataset = KelpSameCoast().get_dataset("val", bands=("b04",))
    expected = dataset[0]["image"]
    restored = pickle.loads(pickle.dumps(dataset))
    assert restored._arrays == {}
    torch.testing.assert_close(restored[0]["image"], expected)


def test_missing_files_are_reported(kelp_files: Path) -> None:
    (kelp_files / "val_mask.npy").unlink()
    with pytest.raises(FileNotFoundError, match="Kelp split not found"):
        KelpSameCoast().get_dataset("val")
    with pytest.raises(MissingDatasetError, match="download kelp"):
        get_datasets("kelp-same-coast", num_workers=0)


@pytest.mark.parametrize(
    ("name", "test_split", "windows"),
    [
        ("kelp-same-coast", "test_same_coast", [0, 1]),
        ("kelp-new-coasts", "test_new_coasts", [0, 1, 2, 3]),
        ("kelp-new-coasts-naip", "test_new_coasts", NAIP_WINDOWS),
    ],
)
def test_locations_cover_each_sets_own_windows(
    kelp_files: Path, name: str, test_split: str, windows: list[int]
) -> None:
    extractor, _ = geography._NAMED_EXTRACTORS[name]
    record = extractor(kelp_files)
    assert record is not None
    expected = [("train", 0), ("train", 1), ("train", 2), ("val", 0), ("val", 1)]
    expected += [(test_split, window) for window in windows]
    assert record["place"].tolist() == [split for split, _ in expected]
    assert record["lon"].tolist() == [-120.0 + window for _, window in expected]


def test_download_is_pinned_and_verified(
    kelp_files: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    names = sorted(path.name for path in kelp_files.iterdir())
    assert list(hub.load_checksums("kelp.sha256")) == names
    checksums = {name: hub.sha256_file(kelp_files / name) for name in names}
    monkeypatch.setattr(download, "load_checksums", lambda manifest: checksums)

    def snapshot_download(local_dir: Path, **kwargs: object) -> None:
        for name in checksums:
            shutil.copy(kelp_files / name, local_dir / name)

    with mock.patch.object(hub, "snapshot_download", side_effect=snapshot_download) as snapshot:
        download.download_datasets(["kelp-new-coasts-naip"], tmp_path / "out")
        assert snapshot.call_args.kwargs["repo_id"] == download.KELP_REPO
        assert snapshot.call_args.kwargs["revision"] == download.KELP_REVISION
        assert snapshot.call_args.kwargs["allow_patterns"] == names
        assert sorted(path.name for path in (tmp_path / "out/kelp").iterdir()) == names
        (kelp_files / "windows.csv").write_text("changed")
        with pytest.raises(ValueError, match="checksum mismatch"):
            download.download_kelp(tmp_path / "out")
