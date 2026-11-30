"""Balanced few-shot training sets for linear probes."""

import numpy as np


def few_shot_indices(
    labels: np.ndarray, shots: int, episode_seed: int, num_classes: int
) -> np.ndarray:
    """Return the sorted indices of exactly ``shots`` training examples of every class.

    Each class's examples are shuffled by ``episode_seed`` alone, and the first ``shots`` are
    kept, so for one episode seed a smaller shot count selects a subset of a larger one.

    Args:
        labels: Single-label training labels in ``[0, num_classes)``, shape ``(n_samples,)``.
        shots: Number of examples to draw from every class.
        episode_seed: Seed of the shuffle.
        num_classes: Number of classes of the dataset.

    Returns:
        Indices into ``labels``, ``shots`` per class.

    Raises:
        ValueError: If ``labels`` is not a one-dimensional integer array or has a label outside
            ``[0, num_classes)``, if ``shots`` is not positive, or if a class (including one
            absent from ``labels``) has fewer than ``shots`` examples.
    """
    if labels.ndim != 1:
        raise ValueError(f"few-shot episodes need single-label labels; got shape {labels.shape}")
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(f"labels must be integers; got {labels.dtype}")
    if shots <= 0:
        raise ValueError(f"shots must be positive; got {shots}")
    if labels.size and (labels.min() < 0 or labels.max() >= num_classes):
        raise ValueError(f"labels must lie in [0, {num_classes})")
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
