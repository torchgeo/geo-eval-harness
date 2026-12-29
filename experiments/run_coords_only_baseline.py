#!/usr/bin/env python3
"""Score EuroSAT from patch coordinates alone: no pixels, no model.

Each test patch takes the label of the nearest training patch by great-circle distance between patch
centers, read from the GeoTIFF georeferencing. A location input can reach this score by label
lookup, so a gain from giving a model coordinates should be read against it.

Expected on the torchgeo splits (16,200 train, 5,400 test)::

    split            beyond 0 km  beyond 1 km  beyond 10 km  constant
    eurosat          0.765        0.721        0.483         0.103
    eurosat-spatial  0.084        0.084        0.084         0.094

"beyond r km" ignores every training patch within r km of the test patch. "constant" always predicts
the most frequent training class.

Run from the repository root::

    python experiments/run_coords_only_baseline.py --root data/eurosat
"""

import argparse
import logging
from collections import Counter
from pathlib import Path

import numpy as np
import rasterio
from sklearn.neighbors import BallTree

logger = logging.getLogger(__name__)

_EARTH_RADIUS_KM = 6371.0088
_EXCLUSION_RADII_KM = (0, 1, 10)
# Enough neighbors to step past every training patch inside the largest radius.
_MAX_NEIGHBORS = 2048


def patch_centers(root: Path) -> dict[str, tuple[str, float, float]]:
    """Map each patch stem to ``(class name, latitude, longitude)`` in degrees."""
    centers = {}
    for path in root.rglob("*.tif"):
        with rasterio.open(path) as src:
            lon, lat = src.lnglat()
        centers[path.stem] = (path.parent.name, lat, lon)
    return centers


def load_split(
    path: Path, centers: dict[str, tuple[str, float, float]]
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(class names, [lat, lon] in radians)`` for one split file."""
    names, lats, lons = zip(
        *(centers[Path(line).stem] for line in path.read_text().split()), strict=True
    )
    return np.array(names), np.radians(np.column_stack([lats, lons]))


def main() -> None:
    """Print the coordinates-only scores for the random and the spatial split."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/eurosat"))
    root = parser.parse_args().root

    centers = patch_centers(root)
    for split in ("eurosat", "eurosat-spatial"):
        train_labels, train_lat_lon = load_split(root / f"{split}-train.txt", centers)
        test_labels, test_lat_lon = load_split(root / f"{split}-test.txt", centers)
        distances, indices = BallTree(train_lat_lon, metric="haversine").query(
            test_lat_lon, k=_MAX_NEIGHBORS
        )
        for radius in _EXCLUSION_RADII_KM:
            allowed = distances * _EARTH_RADIUS_KM >= radius
            if not allowed.any(axis=1).all():
                raise RuntimeError(f"_MAX_NEIGHBORS is too small to exclude {radius} km.")
            nearest = indices[np.arange(len(indices)), allowed.argmax(axis=1)]
            accuracy = np.mean(train_labels[nearest] == test_labels)
            logger.info("%s beyond %d km: %.3f", split, radius, accuracy)
        most_common = Counter(train_labels.tolist()).most_common(1)[0][0]
        logger.info("%s constant: %.3f", split, np.mean(test_labels == most_common))


if __name__ == "__main__":
    main()
