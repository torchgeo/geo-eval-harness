"""Seeded, nested label-ratio subsets of a training split, persisted as index files."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def label_subset_indices(n_train: int, ratio: float, seed: int) -> np.ndarray:
    """Return the sorted training-sample indices kept at a label ratio.

    Subsampling keeps whole samples, never individual pixels. The subset is the prefix of one
    permutation drawn from ``seed``, so for a fixed seed smaller ratios select subsets of larger
    ones.

    Args:
        n_train: Number of samples in the training split.
        ratio: Fraction of samples to keep, in ``(0, 1]``.
        seed: Seed of the permutation.

    Returns:
        Sorted ``int64`` array of ``max(1, round(ratio * n_train))`` distinct indices.

    Raises:
        ValueError: If ``n_train`` is not positive or ``ratio`` is outside ``(0, 1]``.
    """
    if n_train < 1:
        raise ValueError(f"n_train must be positive, got {n_train}")
    if not 0.0 < ratio <= 1.0:
        raise ValueError(f"ratio must be in (0, 1], got {ratio}")
    if ratio == 1.0:
        return np.arange(n_train, dtype=np.int64)
    count = min(n_train, max(1, round(ratio * n_train)))
    permutation = np.random.default_rng(seed).permutation(n_train)
    return np.sort(permutation[:count]).astype(np.int64)


def write_label_subset(path: str | Path, indices: np.ndarray) -> None:
    """Atomically write subset indices as text, one index per line.

    Args:
        path: Destination file; its parent directory must exist.
        indices: One-dimensional array of non-negative integer indices.

    Raises:
        ValueError: If ``indices`` is not a one-dimensional array of non-negative integers.
    """
    values = np.asarray(indices)
    if values.ndim != 1 or not np.issubdtype(values.dtype, np.integer):
        raise ValueError(f"indices must be a 1-D integer array, got {values.dtype} {values.shape}")
    if values.size and values.min() < 0:
        raise ValueError("indices must be non-negative")
    destination = Path(path)
    contents = "".join(f"{int(index)}\n" for index in values)
    staged_path: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as staged:
            staged_path = Path(staged.name)
            staged.write(contents)
            staged.flush()
            os.fsync(staged.fileno())
        os.replace(staged_path, destination)
    finally:
        if staged_path is not None:
            staged_path.unlink(missing_ok=True)


def read_label_subset(path: str | Path) -> np.ndarray:
    """Read subset indices written by :func:`write_label_subset`.

    Args:
        path: Index file with one non-negative integer per line.

    Returns:
        ``int64`` array of the indices in file order.

    Raises:
        ValueError: If a line is not a non-negative integer.
    """
    lines = Path(path).read_text().splitlines()
    if not all(line.isdecimal() for line in lines):
        raise ValueError(f"{path} must contain one non-negative integer per line")
    return np.array([int(line) for line in lines], dtype=np.int64)
