"""Training subsets for few-shot and resampled linear probes."""

import numpy as np


def _check_labels(labels: np.ndarray, num_classes: int) -> None:
    """Require 1-D integer labels in ``[0, num_classes)``."""
    if labels.ndim != 1:
        raise ValueError(f"training subsets need single-label labels; got shape {labels.shape}")
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(f"labels must be integers; got {labels.dtype}")
    if labels.size and (labels.min() < 0 or labels.max() >= num_classes):
        raise ValueError(f"labels must lie in [0, {num_classes})")


def few_shot_indices(
    labels: np.ndarray, shots: int, episode_seed: int, num_classes: int
) -> np.ndarray:
    """Return the sorted indices of ``shots`` training examples of every class.

    For one ``episode_seed``, a smaller shot count selects a subset of a larger one.

    Args:
        labels: Single-label training labels in ``[0, num_classes)``, shape ``(n_samples,)``.
        shots: Number of examples to draw from every class.
        episode_seed: Seed of the shuffle.
        num_classes: Number of classes of the dataset.

    Returns:
        Indices into ``labels``, ``shots`` per class.

    Raises:
        ValueError: If ``labels`` is not 1-D integers in ``[0, num_classes)``, ``shots`` is not
            positive, or a class has fewer than ``shots`` examples.
    """
    _check_labels(labels, num_classes)
    if shots <= 0:
        raise ValueError(f"shots must be positive; got {shots}")
    counts = np.bincount(labels, minlength=num_classes)
    short = np.flatnonzero(counts < shots)
    if short.size:
        raise ValueError(
            f"a {shots}-shot episode needs {shots} examples of every class; "
            f"classes {short.tolist()} have fewer"
        )
    rng = np.random.default_rng(episode_seed)
    picks = [
        rng.permutation(np.flatnonzero(labels == label))[:shots] for label in range(num_classes)
    ]
    return np.sort(np.concatenate(picks))


def stratified_bootstrap_indices(
    labels: np.ndarray, resample_seed: int, num_classes: int
) -> np.ndarray:
    """Return the sorted indices of a stratified bootstrap resample of the training split.

    Every class keeps its size: its examples are drawn with replacement from its own examples.

    Args:
        labels: Single-label training labels in ``[0, num_classes)``, shape ``(n_samples,)``.
        resample_seed: Seed of the draw.
        num_classes: Number of classes of the dataset.

    Returns:
        Indices into ``labels``, as many per class as the class has examples, with repeats.

    Raises:
        ValueError: If ``labels`` is not 1-D integers in ``[0, num_classes)`` or
            ``resample_seed`` is negative.
    """
    _check_labels(labels, num_classes)
    if resample_seed < 0:
        raise ValueError(f"resample_seed must be non-negative; got {resample_seed}")
    rng = np.random.default_rng(resample_seed)
    members = (np.flatnonzero(labels == label) for label in range(num_classes))
    picks = [rng.choice(rows, size=rows.size) for rows in members if rows.size]
    return np.sort(np.concatenate(picks)) if picks else np.array([], dtype=np.intp)
