#!/usr/bin/env python
"""Test whether Gaussianizing frozen embeddings (arXiv:2611.38700) helps image classification.

``embed`` runs the standard CLI with ``run_classification`` replaced by a hook that saves the
train/val/test embeddings of each configuration to ``<stem>.npz``. ``evaluate`` fits every transform
in ``gaussianization.TRANSFORMS`` on the training embeddings and scores Euclidean KNN-5, cosine
KNN-20, the paper's Gaussian-kernel vote, the harness linear probe, and 1/5/10/20-shot linear and
nearest-centroid probes, appending rows to ``results/gaussianization.csv``.

Usage:
    python experiments/run_gaussianization_experiment.py embed --out-dir emb
    python experiments/run_gaussianization_experiment.py evaluate emb/*.npz
"""

import argparse
import csv
import logging
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock
from gaussianization import TRANSFORMS, l2_normalize

import geo_eval_harness.main as harness
from geo_eval_harness.cli import main as cli_main
from geo_eval_harness.config.run import RunConfig, validate_run_config
from geo_eval_harness.few_shot import few_shot_indices
from geo_eval_harness.knn import KNNClassifier
from geo_eval_harness.utils import FeatureSplit, FeatureSplits

logger = logging.getLogger(__name__)

OUTPUT = Path(__file__).resolve().parents[1] / "results" / "gaussianization.csv"
FIELDS = [
    "model",
    "dataset",
    "bands",
    "normalization",
    "transform",
    "evaluator",
    "shots",
    "accuracy",
    "std",
    "detail",
]
RHOS = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
SHOTS = [1, 5, 10, 20]
EPISODES = 5
CHUNK = 1024

# (preset, bands, normalization, dataset); OlmoEarth ignores --normalization, so model only.
CONFIGS = [
    *[
        (preset, bands, norm, "eurosat-spatial")
        for preset, bands, norm in [
            ("timm/vit/vit_large_patch16_dinov3", "rgb", "dataset"),
            ("clip/georsclip_vit_l14", "rgb", "dataset"),
            ("torchgeo/dofa_large", "all", "dataset"),
            ("torchgeo/croma_base", "all", "dataset"),
            ("olmoearth_v1_2_base", "all", "model"),
            ("terratorch/terramind_v1_base", "all", "dataset"),
            ("timm/resnet50", "rgb", "dataset"),
            ("rcf", "rgb", "dataset"),
        ]
    ],
    *[
        (preset, bands, norm, "eurosat-sar-spatial")
        for preset, bands, norm in [
            ("torchgeo/croma_base_s1", "vv,vh", "dataset"),
            ("torchgeo/vitb14_dinov2_s1_grd_softcon", "all", "dataset"),
            ("torchgeo/dofa_large", "all", "dataset"),
            ("olmoearth_v1_2_base", "all", "model"),
            ("timm/vit/vit_large_patch16_dinov3", "rgb", "dataset"),
            ("rcf", "rgb", "dataset"),
        ]
    ],
]


def embed(out_dir: Path, datasets: list[str] | None) -> None:
    """Save train/val/test embeddings for every configuration in ``CONFIGS``."""
    out_dir.mkdir(parents=True, exist_ok=True)

    def save_splits(cfg, _plan, model, loaders, meta, *, strict=False) -> Iterator:  # noqa: ARG001
        device = torch.device(cfg.runtime.device)
        arrays = {}
        for split in ("train", "val", "test"):
            x, y = harness.embed_split(model, getattr(loaders, split), device, verbose=False)
            arrays[f"x_{split}"], arrays[f"y_{split}"] = x.astype(np.float32), y
        parts = [
            meta["name"].replace("/", "_"),
            meta["dataset"],
            str(meta["bands"]).replace(",", "-"),
        ]
        np.savez(out_dir / f"{'__'.join([*parts, meta['normalization']])}.npz", **arrays)
        return iter(())

    harness.run_classification = save_splits
    for preset, bands, norm, dataset in CONFIGS:
        if datasets and dataset not in datasets:
            continue
        argv = ["run", "--model", preset, "--bands", bands, "--normalization", norm]
        argv += ["--dataset", dataset, "--methods", "knn", "--output-dir", str(out_dir / "unused")]
        start = time.time()
        cli_main(argv)
        logger.info("embedded %s %s %s in %.0fs", preset, bands, dataset, time.time() - start)
        torch.cuda.empty_cache()


def _map_splits(splits: FeatureSplits, fn: Callable[[np.ndarray], np.ndarray]) -> FeatureSplits:
    parts = (splits.train, splits.val, splits.test)
    return FeatureSplits(*(FeatureSplit(fn(s.features), s.labels) for s in parts))


def knn_accuracy(train: FeatureSplit, test: FeatureSplit, k: int) -> float:
    """Return the accuracy of the harness Euclidean KNN."""
    clf = KNNClassifier(n_neighbors=k, device="cuda").fit(train.features, train.labels)
    return float(np.mean(clf.predict(test.features) == test.labels))


@torch.inference_mode()
def _squared_distances(bank: np.ndarray, queries: np.ndarray) -> Iterator[torch.Tensor]:
    t = torch.from_numpy(bank).cuda().double()
    t_sq = (t * t).sum(1)
    for start in range(0, len(queries), CHUNK):
        q = torch.from_numpy(queries[start : start + CHUNK]).cuda().double()
        yield ((q * q).sum(1, keepdim=True) + t_sq - 2 * q @ t.T).clamp_min(0)


@torch.inference_mode()
def kernel_predict(train: FeatureSplit, queries: np.ndarray, h2: float) -> np.ndarray:
    """Predict with the paper's normalized Gaussian-kernel vote over the training bank (Eq. 1)."""
    n_classes = int(train.labels.max()) + 1
    onehot = torch.nn.functional.one_hot(torch.from_numpy(train.labels).cuda(), n_classes).double()
    scores = [
        torch.softmax(-d2 / (2 * h2), dim=1) @ onehot
        for d2 in _squared_distances(train.features, queries)
    ]
    return torch.cat(scores).argmax(1).cpu().numpy()


def kernel_accuracy(splits: FeatureSplits) -> tuple[float, float]:
    """Select the bandwidth ``h^2 = rho * m`` on validation data and score the test split.

    ``m`` is the median over validation samples of the squared distance to the nearest training
    sample, as in the paper.
    """
    mins = torch.cat(
        [d2.min(1).values for d2 in _squared_distances(splits.train.features, splits.val.features)]
    )
    median = float(mins.median())
    val = {
        rho: np.mean(
            kernel_predict(splits.train, splits.val.features, rho * median) == splits.val.labels
        )
        for rho in RHOS
    }
    rho = max(val, key=val.get)
    test_pred = kernel_predict(splits.train, splits.test.features, rho * median)
    return float(np.mean(test_pred == splits.test.labels)), rho


def centroid_accuracy(train: FeatureSplit, test: FeatureSplit) -> float:
    """Return the accuracy of the nearest class mean under cosine similarity."""
    classes = np.unique(train.labels)
    centroids = l2_normalize(np.stack([train.features[train.labels == c].mean(0) for c in classes]))
    pred = classes[(l2_normalize(test.features) @ centroids.T).argmax(1)]
    return float(np.mean(pred == test.labels))


def few_shot_rows(splits: FeatureSplits, cfg: RunConfig, c_values: list[float]) -> Iterator[tuple]:
    """Yield (evaluator, shots, mean, std) for linear and centroid probes over the episodes."""
    n_classes = int(splits.train.labels.max()) + 1
    for shots in SHOTS:
        linear, centroid = [], []
        for seed in range(EPISODES):
            idx = few_shot_indices(splits.train.labels, shots, seed, n_classes)
            train = FeatureSplit(splits.train.features[idx], splits.train.labels[idx])
            episode = FeatureSplits(train, splits.val, splits.test)
            score = harness.evaluate_few_shot_episode(
                episode, c_values, cfg, shots=shots, episode_seed=seed
            )
            linear.append(score[0])
            centroid.append(centroid_accuracy(train, splits.test))
        yield "fs_linear", shots, np.mean(linear), np.std(linear)
        yield "fs_centroid", shots, np.mean(centroid), np.std(centroid)


def evaluate_transform(
    splits: FeatureSplits, cfg: RunConfig, c_values: list[float]
) -> Iterator[tuple]:
    """Yield (evaluator, shots, accuracy, std, detail) for one transformed split set."""
    unit = _map_splits(splits, l2_normalize)
    yield "knn5", "all", knn_accuracy(splits.train, splits.test, 5), None, ""
    yield "knn20_cos", "all", knn_accuracy(unit.train, unit.test, 20), None, ""
    kernel, rho = kernel_accuracy(splits)
    yield "kernel", "all", kernel, None, f"rho={rho}"
    yield "linear", "all", harness.evaluate_logistic(splits, c_values, cfg)[0], None, ""
    for evaluator, shots, mean, std in few_shot_rows(splits, cfg, c_values):
        yield evaluator, shots, mean, std, ""


def evaluate(path: Path, output: Path) -> None:
    """Score every transform on one embedding file and append the rows to ``output``."""
    model, dataset, bands, normalization = path.stem.split("__")
    data = np.load(path)
    raw = FeatureSplits(
        *(
            FeatureSplit(data[f"x_{s}"].astype(np.float64), data[f"y_{s}"])
            for s in ("train", "val", "test")
        )
    )
    cfg = validate_run_config(
        {
            "model": {"name": "rcf"},
            "datasets": ["eurosat"],
            "runtime": {"device": "cuda"},
            "classification": {"bootstrap_samples": 100},
        }
    )
    linear = cfg.classification.linear
    c_values = (
        10 ** np.linspace(linear.c_log10_start, linear.c_log10_stop, linear.c_count)
    ).tolist()
    rows = []
    for name, fitter in TRANSFORMS.items():
        transform = fitter(raw.train.features)
        splits = _map_splits(raw, lambda x, t=transform: t(x).astype(np.float32))
        for evaluator, shots, accuracy, std, detail in evaluate_transform(splits, cfg, c_values):
            rows.append(
                [
                    model,
                    dataset,
                    bands,
                    normalization,
                    name,
                    evaluator,
                    shots,
                    f"{accuracy:.4f}",
                    "" if std is None else f"{std:.4f}",
                    detail,
                ]
            )
            logger.info("%s %s %s shots=%s acc=%.4f", path.stem, name, evaluator, shots, accuracy)
    with FileLock(f"{output}.lock"):
        new = not output.exists()
        with output.open("a", newline="") as fh:
            writer = csv.writer(fh, lineterminator="\n")
            if new:
                writer.writerow(FIELDS)
            writer.writerows(rows)


def main() -> int:
    """Dispatch the ``embed`` and ``evaluate`` subcommands."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    embed_parser = sub.add_parser("embed")
    embed_parser.add_argument("--out-dir", type=Path, required=True)
    embed_parser.add_argument("--dataset", action="append")
    eval_parser = sub.add_parser("evaluate")
    eval_parser.add_argument("paths", type=Path, nargs="+")
    eval_parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.command == "embed":
        embed(args.out_dir, args.dataset)
    else:
        for path in args.paths:
            evaluate(path, args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
