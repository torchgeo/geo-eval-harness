from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
import tacoreader
import torch

from geo_eval_harness.datasets import get_bench_dataset_class
from geo_eval_harness.datasets.biomassters import BioMassters
from geo_eval_harness.datasets.geobench_v2 import v2_checksums
from geo_eval_harness.datasets.loading import get_datasets

SIZE = 4


class _FakeTortilla(pd.DataFrame):
    """Mimic ``TortillaDataFrame``: ``read`` returns a nested frame or a raster path."""

    @property
    def _constructor(self) -> type["_FakeTortilla"]:
        return _FakeTortilla

    def read(self, index: int) -> object:
        return self["internal:subfile"].iloc[index]


def _write(path: Path, values: list[float]) -> str:
    data = np.stack([np.full((SIZE, SIZE), v, dtype=np.float32) for v in values])
    with rasterio.open(
        path, "w", driver="GTiff", height=SIZE, width=SIZE, count=len(values), dtype="float32"
    ) as dst:
        dst.write(data)
    return str(path)


def _chip(root: Path, name: str, agb: float) -> _FakeTortilla:
    """Two S1 and two S2 frames: S1 has no-data in VV_desc, S2 an 11th channel."""
    s1 = [-10.0, -16.0, -9999.0, float("nan")]
    s2 = [float(100 * (i + 1)) for i in range(11)]
    rows = [
        ("S1", _write(root / f"{name}_s1_0.tif", s1)),
        ("S1", _write(root / f"{name}_s1_1.tif", [0.0] * 4)),
        ("S2", _write(root / f"{name}_s2_0.tif", s2)),
        ("S2", _write(root / f"{name}_s2_1.tif", [0.0] * 11)),
        ("AGBM", _write(root / f"{name}_agbm.tif", [agb])),
    ]
    return _FakeTortilla(
        {"modality": [m for m, _ in rows], "internal:subfile": [p for _, p in rows]}
    )


@pytest.fixture
def biomassters(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "data" / "geobenchv2" / "biomassters"
    root.mkdir(parents=True)
    for name in v2_checksums("biomassters"):
        (root / name).touch()
    splits = ["train", "validation", "test", "train"]
    frame = _FakeTortilla(
        {
            "tortilla:data_split": splits,
            "internal:subfile": [_chip(tmp_path, f"c{i}", 100.0 * i) for i in range(len(splits))],
        }
    )
    loaded: list[list[str]] = []

    def load(paths: list[str]) -> _FakeTortilla:
        loaded.append(paths)
        return frame

    monkeypatch.setattr(tacoreader, "load", load)
    return loaded


def test_reads_every_pinned_part_and_maps_splits(biomassters: list[list[str]]) -> None:
    bench = get_bench_dataset_class("biomassters")()
    sizes = {split: len(bench.get_dataset(split)) for split in ("train", "val", "test")}
    assert sizes == {"train": 2, "val": 1, "test": 1}
    assert [Path(p).name for p in biomassters[0]] == sorted(v2_checksums("biomassters"))
    assert len(biomassters[0]) == 7


def test_first_frames_s1_nodata_and_raw_target(biomassters: list[list[str]]) -> None:
    sample = get_bench_dataset_class("biomassters")().get_dataset("train")[1]
    image_means = sample["image"].mean(dim=(1, 2)).tolist()
    assert image_means == [-10.0, -16.0, 0.0, 0.0, *(100.0 * (i + 1) for i in range(10))]
    torch.testing.assert_close(sample["mask"], torch.full((SIZE, SIZE), 300.0))


def test_rgb_reads_only_s2_and_normalizes_resized_target(biomassters: list[list[str]]) -> None:
    _, train_loader, _ = get_datasets(
        dataset_name="biomassters", bands="rgb", image_size=8, batch_size=2, num_workers=0
    )
    batch = next(iter(train_loader))
    assert batch["image"].shape == (2, 3, 8, 8)
    assert batch["image"][:, :, 0, 0].tolist() == [[300.0, 200.0, 100.0]] * 2
    assert batch["mask"].shape == (2, 8, 8)
    assert batch["mask"].dtype == torch.float32
    expected = BioMassters.target_normalization.normalize(torch.tensor([0.0, 300.0]))
    torch.testing.assert_close(batch["mask"].mean(dim=(1, 2)).sort().values, expected)


def test_rejects_time_series(biomassters: list[list[str]]) -> None:
    with pytest.raises(ValueError, match="one time step"):
        get_bench_dataset_class("biomassters")().get_dataset("train", time_steps=2)
