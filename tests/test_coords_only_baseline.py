"""Tests for the coordinates-only EuroSAT baseline."""

import logging
import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from experiments import run_coords_only_baseline as baseline


def _write_patch(root: Path, stem: str, center: tuple[float, float], crs: str) -> None:
    """Write a 640 m patch whose center is ``center`` in ``crs``."""
    path = root / stem.split("_")[0] / f"{stem}.tif"
    path.parent.mkdir(parents=True, exist_ok=True)
    x, y = center
    profile = {
        "driver": "GTiff",
        "height": 64,
        "width": 64,
        "count": 1,
        "dtype": "uint8",
        "crs": crs,
        "transform": from_origin(x - 320, y + 320, 10, 10),
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(np.zeros((1, 64, 64), dtype=np.uint8))


def _points(*rows: tuple[int, float]) -> tuple[np.ndarray, np.ndarray]:
    """Return labels and coordinates for ``(label, longitude in degrees)`` on the equator."""
    labels = np.array([label for label, _ in rows])
    return labels, np.radians([[0.0, lon] for _, lon in rows])


def test_patch_centers_keep_each_patch_with_its_own_utm_zone(tmp_path: Path) -> None:
    # Easting 500 km is the central meridian: 15 degrees in zone 33 and 9 degrees in zone 32.
    _write_patch(tmp_path, "Forest_1", (500_000, 0), "EPSG:32633")
    _write_patch(tmp_path, "River_1", (500_000, 0), "EPSG:32632")

    centers = baseline.patch_centers(tmp_path)

    assert {stem: center[0] for stem, center in centers.items()} == {
        "Forest_1": "Forest",
        "River_1": "River",
    }
    assert centers["Forest_1"][1:] == pytest.approx((0.0, 15.0), abs=1e-6)
    assert centers["River_1"][1:] == pytest.approx((0.0, 9.0), abs=1e-6)


@pytest.mark.parametrize(("exclusion_km", "accuracy"), [(0.0, 1.0), (1.0, 1.0), (10.0, 0.0)])
def test_exclusion_skips_training_patches_within_the_radius(
    exclusion_km: float, accuracy: float
) -> None:
    # 0.01 degrees on the equator is 1.1 km, so only the 10 km radius drops the matching patch.
    train = _points((0, 0.0), (1, 0.5))
    test = _points((0, 0.01))
    assert baseline.nearest_label_accuracy(train, test, exclusion_km) == accuracy


def test_exclusion_rejects_test_patches_without_a_distant_neighbor() -> None:
    with pytest.raises(RuntimeError, match="within 10 km"):
        baseline.nearest_label_accuracy(_points((0, 0.0)), _points((0, 0.01)), 10.0)


def test_main_scores_both_splits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    centers = {
        "Forest_1": (500_000, 0),
        "Forest_2": (500_640, 0),
        "Forest_3": (500_000, 640),
        "River_1": (600_000, 0),
        "River_2": (600_640, 0),
    }
    for stem, center in centers.items():
        _write_patch(tmp_path, stem, center, "EPSG:32633")
    splits = {
        "eurosat-train": ["Forest_1", "Forest_3", "River_1"],
        "eurosat-test": ["Forest_2", "River_2"],
        "eurosat-spatial-train": ["Forest_1", "Forest_2", "Forest_3"],
        "eurosat-spatial-test": ["River_1", "River_2"],
    }
    for name, stems in splits.items():
        (tmp_path / f"{name}.txt").write_text("".join(f"{stem}.jpg\n" for stem in stems))
    monkeypatch.setattr(sys, "argv", ["run_coords_only_baseline.py", "--root", str(tmp_path)])
    caplog.set_level(logging.INFO)

    assert baseline.main() == 0

    assert [message.split() for message in caplog.messages[-2:]] == [
        ["eurosat", "1.000", "0.000", "0.000", "0.500"],
        ["eurosat-spatial", "0.000", "0.000", "0.000", "0.000"],
    ]


def test_main_reports_a_missing_dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["run_coords_only_baseline.py", "--root", str(tmp_path)])
    assert baseline.main() == 1
