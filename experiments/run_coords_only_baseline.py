#!/usr/bin/env python3
"""Score EuroSAT from patch coordinates alone: no pixels, no model.

Each test patch takes the label of the nearest training patch by great-circle distance between patch
centers, read from the GeoTIFF georeferencing. A location input can reach this score by label
lookup, so a gain from giving a model coordinates should be read against it.

Expected on the torchgeo splits (16,200 train, 5,400 test)::

    split            1-NN    beyond 1 km  beyond 10 km  constant
    eurosat          0.765   0.721        0.483         0.103
    eurosat-spatial  0.084   0.084        0.084         0.094

"beyond r km" ignores every training patch within r km of the test patch. "constant" always predicts
the most frequent training class.

Run from the repository root::

    python experiments/run_coords_only_baseline.py --root data/eurosat
"""

import argparse
import logging
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import transform
from sklearn.neighbors import BallTree

logger = logging.getLogger(__name__)

_EARTH_RADIUS_KM = 6371.0088
_EXCLUSION_RADII_KM = (0.0, 1.0, 10.0)
# Enough neighbors to step past every training patch inside the largest radius.
_MAX_NEIGHBORS = 2048


def patch_centers(root: Path) -> dict[str, tuple[str, float, float]]:
    """Map each patch stem to ``(class name, latitude, longitude)`` in degrees."""
    centers: dict[str, tuple[str, float, float]] = {}
    for path in sorted(root.rglob("*.tif")):
        with rasterio.open(path) as src:
            left, bottom, right, top = src.bounds
            lons, lats = transform(src.crs, "EPSG:4326", [(left + right) / 2], [(bottom + top) / 2])
        centers[path.stem] = (path.parent.name, lats[0], lons[0])
    return centers


def load_split(
    root: Path, name: str, centers: dict[str, tuple[str, float, float]], classes: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(labels, [lat, lon] in radians)`` for one split file."""
    stems = [
        Path(line.strip()).stem for line in (root / name).read_text().splitlines() if line.strip()
    ]
    labels = np.array([classes.index(centers[stem][0]) for stem in stems])
    lat_lon = np.radians(np.array([centers[stem][1:] for stem in stems]))
    return labels, lat_lon


def nearest_label_accuracy(
    train: tuple[np.ndarray, np.ndarray], test: tuple[np.ndarray, np.ndarray], exclusion_km: float
) -> float:
    """Accuracy of copying the nearest training label farther than ``exclusion_km``."""
    train_labels, train_lat_lon = train
    test_labels, test_lat_lon = test
    k = 1 if exclusion_km == 0 else min(_MAX_NEIGHBORS, len(train_labels))
    distances, indices = BallTree(train_lat_lon, metric="haversine").query(test_lat_lon, k=k)
    allowed = distances * _EARTH_RADIUS_KM > exclusion_km
    if exclusion_km > 0 and not allowed.any(axis=1).all():
        raise RuntimeError(
            f"some test patches have all {k} nearest training patches within {exclusion_km:g} km"
        )
    first_allowed = (
        allowed.argmax(axis=1) if exclusion_km > 0 else np.zeros(len(test_labels), dtype=int)
    )
    predicted = train_labels[indices[np.arange(len(test_labels)), first_allowed]]
    return float(np.mean(predicted == test_labels))


def main() -> int:
    """Print the coordinates-only scores for the random and the spatial split."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/eurosat"))
    args = parser.parse_args()

    centers = patch_centers(args.root)
    if not centers:
        logger.error("no GeoTIFFs under %s", args.root)
        return 1
    classes = sorted({class_name for class_name, _, _ in centers.values()})
    logger.info("%d patches, %d classes", len(centers), len(classes))

    header = "  ".join(
        ["split".ljust(16), "1-NN  "]
        + [f"beyond {radius:g} km".ljust(12) for radius in _EXCLUSION_RADII_KM[1:]]
        + ["constant"]
    )
    logger.info(header)
    for prefix in ("eurosat", "eurosat-spatial"):
        train = load_split(args.root, f"{prefix}-train.txt", centers, classes)
        test = load_split(args.root, f"{prefix}-test.txt", centers, classes)
        scores = [nearest_label_accuracy(train, test, radius) for radius in _EXCLUSION_RADII_KM]
        constant = float(np.mean(test[0] == Counter(train[0].tolist()).most_common(1)[0][0]))
        logger.info(
            "  ".join(
                [prefix.ljust(16), f"{scores[0]:.3f} "]
                + [f"{score:.3f}".ljust(12) for score in scores[1:]]
                + [f"{constant:.3f}"]
            )
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
