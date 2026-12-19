#!/usr/bin/env python3
"""Clay v1.5 kNN-5 on EuroSAT with true patch coordinates against zeroed coordinates.

The harness wrapper passes zeros for Clay's ``time`` and ``latlon``. This script keeps the
harness data loading, model construction and kNN, and swaps only ``latlon``:

- ``zero``: zeros, as the harness wrapper passes.
- ``trained``: ``[sin lon, cos lon, sin lat, cos lat]``, the order Clay v1.5 was trained with.
  stacchip ``prechip.py`` unpacks ``lon_norm, lat_norm = normalize_latlon(bounds)`` while that
  function returns the latitude pair first, and the datamodule stacks ``(lat_norm, lon_norm)``.
- ``documented``: ``[sin lat, cos lat, sin lon, cos lon]``, the order in Clay's tutorials.

Coordinates are patch centers in EPSG:4326 from the GeoTIFF georeferencing, read as
``coords_only_baseline.py`` reads them, in radians before the sine and cosine. ``time`` stays
zero in every arm: EuroSAT has no acquisition dates. Clay zeroed time and location together
for 20% of its training chips, so location without time is an input it was not trained on.

Both splits cover the same 27,000 patches, so each arm is embedded once, and cached per
default-split file so an interrupted run resumes.

Expected on the torchgeo splits (16,200 train, 5,400 test), with dataset normalization::

    split            zero    trained  documented
    eurosat          0.9176  0.9187   0.9174
    eurosat-spatial  0.7519  0.7541   0.7546

Usage::

    $ python scripts/clay_latlon_eurosat.py --root data/eurosat --cache outputs/clay_latlon
"""

import argparse
import logging
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch
from coords_only_baseline import patch_centres
from tqdm import tqdm

from geo_eval_harness.config.presets import resolve_run_config
from geo_eval_harness.config.run import validate_run_config
from geo_eval_harness.datasets.loading import get_bench_dataset_class, get_datasets
from geo_eval_harness.knn import KNNClassifier
from geo_eval_harness.main import instantiate_dataset_model
from geo_eval_harness.models.interface import forward_model_batch
from geo_eval_harness.results import bootstrap_accuracy
from geo_eval_harness.utils import pooled_features

logger = logging.getLogger(__name__)

ARMS = ("zero", "trained", "documented")
_SEED = 0
_BOOTSTRAP = 200
_PAIRED_BOOTSTRAP = 2000


def encode_latlon(lat_deg: np.ndarray, lon_deg: np.ndarray, arm: str) -> np.ndarray:
    """Return Clay's four location values per patch for one arm."""
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    lat_pair = np.stack([np.sin(lat), np.cos(lat)], axis=1)
    lon_pair = np.stack([np.sin(lon), np.cos(lon)], axis=1)
    if arm == "zero":
        return np.zeros((len(lat), 4), dtype=np.float32)
    if arm == "trained":
        return np.hstack([lon_pair, lat_pair]).astype(np.float32)
    if arm == "documented":
        return np.hstack([lat_pair, lon_pair]).astype(np.float32)
    raise ValueError(f"unknown arm {arm!r}")


def install_latlon(backbone: torch.nn.Module) -> None:
    """Make the Clay wrapper read ``backbone.latlon`` instead of zeros; ``None`` keeps zeros."""
    backbone.latlon = None

    def forward(self: Any, x: torch.Tensor, *, waves: torch.Tensor, gsd: float) -> torch.Tensor:
        time = torch.zeros(x.shape[0], 4, device=x.device, dtype=x.dtype)
        latlon = time if self.latlon is None else self.latlon.to(device=x.device, dtype=x.dtype)
        if latlon.shape != time.shape:
            raise ValueError(f"latlon shape {tuple(latlon.shape)} != {tuple(time.shape)}")
        encoded, _, _, _ = self.clay_encoder(
            {
                "pixels": x,
                "time": time,
                "latlon": latlon,
                "gsd": torch.tensor(gsd, dtype=torch.float32),
                "waves": waves,
            }
        )
        return encoded

    backbone.forward = types.MethodType(forward, backbone)


def build(
    normalization: str, batch_size: int, workers: int, device: torch.device
) -> tuple[Any, list[Any]]:
    """Return the harness model and the three unshuffled default-split loaders."""
    cfg = validate_run_config(
        {
            "model": {"name": "terratorch/clay_v1_5"},
            "datasets": ["eurosat"],
            "input": {"bands": "all", "normalization": normalization},
        }
    )
    cfg, preset = resolve_run_config(cfg, "eurosat")
    torch.manual_seed(_SEED)
    torch.set_float32_matmul_precision(cfg.runtime.matmul_precision)
    train_dataset, *loaders = get_datasets(
        dataset_name="eurosat",
        batch_size=batch_size,
        num_workers=workers,
        return_val=True,
        image_size=cfg.input.image_size,
        interpolation=cfg.input.interpolation,
        bands=cfg.input.bands,
        shuffle_train=False,
    )
    bench = get_bench_dataset_class("eurosat")()
    model = instantiate_dataset_model(cfg, preset, bench, train_dataset, device)
    logger.info(
        "Clay v1.5: normalization=%s image_size=%s gsd=%.3g m bands=%s",
        model.effective_normalization,
        cfg.input.image_size,
        model.gsd,
        ",".join(model.model_bands),
    )
    return model, loaders


def check_zero_arm_matches_wrapper(model: Any, loader: Any, device: torch.device) -> None:
    """The patched forward with no coordinates must equal the unpatched wrapper."""
    images = next(iter(loader))["image"][:8].to(device)
    with torch.inference_mode():
        before = forward_model_batch(model, images)
        install_latlon(model.backbone)
        after = forward_model_batch(model, images)
    if not torch.equal(before, after):
        raise RuntimeError("patched Clay forward differs from the harness wrapper at zero latlon")


def embed(
    model: Any,
    loader: Any,
    centers: dict[str, tuple[str, float, float]],
    arm: str,
    device: torch.device,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Embed every patch of one default split under one arm."""
    dataset = loader.dataset
    stems = [Path(path).stem for path, _ in dataset.imgs]
    features: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    offset = 0
    for batch in tqdm(loader, desc=f"{arm} ({dataset.split})", mininterval=30):
        batch_stems = stems[offset : offset + len(batch["image"])]
        batch_labels = batch["label"].numpy()
        for stem, label in zip(batch_stems, batch_labels, strict=True):
            if dataset.classes[label] != centers[stem][0]:
                raise RuntimeError(f"loader order does not match the file list at {stem}")
        lat = np.array([centers[stem][1] for stem in batch_stems])
        lon = np.array([centers[stem][2] for stem in batch_stems])
        model.backbone.latlon = torch.from_numpy(encode_latlon(lat, lon, arm))
        with torch.inference_mode():
            output = forward_model_batch(model, batch["image"].to(device))
        features.append(pooled_features(output))
        labels.append(batch_labels)
        offset += len(batch_stems)
    if offset != len(stems):
        raise RuntimeError(f"embedded {offset} of {len(stems)} patches")
    return stems, np.concatenate(features), np.concatenate(labels)


def split_stems(root: Path, name: str) -> list[str]:
    """Return the patch stems listed in one split file."""
    return [
        Path(line.strip()).stem for line in (root / name).read_text().splitlines() if line.strip()
    ]


def paired_delta(correct_a: np.ndarray, correct_b: np.ndarray) -> tuple[float, float, float]:
    """Accuracy of ``a`` minus ``b`` on the same test patches, with a paired bootstrap 95% CI."""
    difference = correct_a.astype(np.float64) - correct_b.astype(np.float64)
    rng = np.random.default_rng(_SEED)
    index = rng.integers(0, len(difference), size=(_PAIRED_BOOTSTRAP, len(difference)))
    low, high = np.percentile(difference[index].mean(axis=1), [2.5, 97.5])
    return float(difference.mean()), float(low), float(high)


def main() -> int:
    """Embed each arm once, then score kNN-5 on the random and the spatial split."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/eurosat"))
    parser.add_argument("--cache", type=Path, default=Path("outputs/clay_latlon"))
    parser.add_argument("--normalization", choices=("dataset", "model"), default="dataset")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)

    centers = patch_centres(args.root)
    if not centers:
        logger.error("no GeoTIFFs under %s", args.root)
        return 1
    lats = np.array([lat for _, lat, _ in centers.values()])
    lons = np.array([lon for _, _, lon in centers.values()])
    logger.info(
        "%d patches, lat %.2f to %.2f, lon %.2f to %.2f degrees",
        len(centers),
        lats.min(),
        lats.max(),
        lons.min(),
        lons.max(),
    )

    args.cache.mkdir(parents=True, exist_ok=True)
    embedded: dict[str, tuple[list[str], np.ndarray, np.ndarray]] = {}
    model = loaders = None
    for arm in args.arms:
        stems: list[str] = []
        features: list[np.ndarray] = []
        labels: list[np.ndarray] = []
        for position, split in enumerate(("train", "val", "test")):
            path = args.cache / f"{args.normalization}-{arm}-{split}.npz"
            if not path.exists():
                if model is None:
                    model, loaders = build(
                        args.normalization, args.batch_size, args.workers, device
                    )
                    check_zero_arm_matches_wrapper(model, loaders[0], device)
                part = embed(model, loaders[position], centers, arm, device)
                np.savez(path, stems=np.array(part[0]), features=part[1], labels=part[2])
            with np.load(path) as saved:
                stems += saved["stems"].tolist()
                features.append(saved["features"])
                labels.append(saved["labels"])
        embedded[arm] = (stems, np.concatenate(features), np.concatenate(labels))

    logger.info("normalization=%s", args.normalization)
    for prefix in ("eurosat", "eurosat-spatial"):
        correct: dict[str, np.ndarray] = {}
        for arm in args.arms:
            stems, features, labels = embedded[arm]
            row = {stem: index for index, stem in enumerate(stems)}
            train = np.array([row[stem] for stem in split_stems(args.root, f"{prefix}-train.txt")])
            test = np.array([row[stem] for stem in split_stems(args.root, f"{prefix}-test.txt")])
            knn = KNNClassifier(n_neighbors=5, device=args.device)
            knn.fit(features[train], labels[train])
            predicted = knn.predict(features[test])
            accuracy, low, high = bootstrap_accuracy(
                labels[test], predicted, n_boot=_BOOTSTRAP, seed=_SEED
            )
            correct[arm] = predicted == labels[test]
            logger.info(
                "%-16s %-10s kNN-5 %.4f (95%% CI %.4f-%.4f) train=%d test=%d",
                prefix,
                arm,
                accuracy,
                low,
                high,
                len(train),
                len(test),
            )
        for arm in [arm for arm in args.arms if arm != "zero" and "zero" in correct]:
            delta, low, high = paired_delta(correct[arm], correct["zero"])
            logger.info(
                "%-16s %-10s minus zero %+.4f (95%% CI %+.4f to %+.4f)",
                prefix,
                arm,
                delta,
                low,
                high,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
