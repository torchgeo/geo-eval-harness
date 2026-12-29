"""Intrinsic dimension (ID) and spectrum diagnostics for feature embeddings.

Compute one scalar per estimator with ``torchid`` (https://github.com/isaaccorley/torchid).

Centered embeddings provide effective rank, participation ratio, variance explained, and anisotropy.
These spectrum diagnostics do not require torchid.

Use raw embeddings, without L2 normalization, to match the KNN and linear probes.
"""

import logging
from typing import Any, get_args

import numpy as np
import torch

from geo_eval_harness.config.run import IntrinsicDimensionEstimator
from geo_eval_harness.devices import resolve_device

logger = logging.getLogger(__name__)

SUPPORTED_ESTIMATORS: tuple[str, ...] = get_args(IntrinsicDimensionEstimator)

_NON_DISTANCE_ESTIMATORS: frozenset[str] = frozenset({"lPCA", "FisherS"})

FEATURE_SPECTRUM_METRICS: tuple[str, ...] = (
    "effective_rank",
    "participation_ratio",
    "pc1_variance_ratio",
    "pc10_variance_ratio",
    "spectral_anisotropy",
)


class DegenerateManifoldError(ValueError):
    """Raised when an estimator returns a non-finite intrinsic dimension."""


class DegenerateSpectrumError(ValueError):
    """Feature spectrum is undefined because the centered matrix has no variance."""


def _load_estimator(name: str) -> type:
    """Lazy-import a torchid global estimator class by name."""
    from torchid import estimators as _est

    if not hasattr(_est, name):
        raise ValueError(
            f"Unknown torchid estimator '{name}'. Supported: {', '.join(SUPPORTED_ESTIMATORS)}."
        )
    return getattr(_est, name)


def _subsample(X: np.ndarray, max_samples: int | None, seed: int) -> np.ndarray:
    """Deterministically subsample rows of X if it exceeds max_samples."""
    if max_samples is None or X.shape[0] <= max_samples:
        return X
    rng = np.random.default_rng(seed)
    idx = rng.choice(X.shape[0], size=max_samples, replace=False)
    return X[idx]


def _validate_max_samples(max_samples: int | None) -> None:
    if max_samples is not None and (
        isinstance(max_samples, bool) or not isinstance(max_samples, int) or max_samples < 2
    ):
        raise ValueError(
            f"max_samples must be an integer of at least 2 or None, got {max_samples!r}"
        )


def compute_feature_spectrum(
    X: np.ndarray,
    max_samples: int | None = 10_000,
    seed: int = 0,
) -> dict[str, float]:
    """Compute scale-invariant spectral diagnostics on centered embeddings.

    Squared singular values of centered features give normalized variance shares ``p``.
    Effective rank is ``exp(H(p))``; participation ratio is ``1 / sum(p**2)``.

    Spectral anisotropy is ``(d_eff * p[0] - 1) / (d_eff - 1)``.
    Centering limits the rank to ``d_eff = min(d, n - 1)``.
    Using ``d`` alone would bias small splits upward, even with evenly spread variance.

    Args:
        X: Feature matrix of shape ``(n_samples, n_features)``.
        max_samples: Cap row count via deterministic random subsampling.
            ``None`` disables subsampling.
        seed: RNG seed for subsampling determinism.

    Returns:
        Mapping containing effective rank, participation ratio, variance
        explained by PC1 and the first 10 PCs, and spectral anisotropy.

    Raises:
        ValueError: If the input is not a finite 2-D matrix with at least two
            samples and one feature.
        DegenerateSpectrumError: If centering leaves no feature variance.
    """
    if X.ndim != 2:
        raise ValueError(f"X must be 2D, got shape {X.shape}")
    if X.shape[0] < 2:
        raise ValueError(f"X must contain at least two samples, got shape {X.shape}")
    if X.shape[1] < 1:
        raise ValueError(f"X must contain at least one feature, got shape {X.shape}")
    if not np.isfinite(X).all():
        raise ValueError("X must contain only finite values")
    _validate_max_samples(max_samples)

    Xs = np.asarray(_subsample(X, max_samples, seed), dtype=np.float64)
    centered = Xs - Xs.mean(axis=0, keepdims=True)
    singular_values = np.linalg.svd(centered, compute_uv=False, full_matrices=False)
    variances = singular_values**2
    total_variance = float(variances.sum())
    if not np.isfinite(total_variance) or total_variance <= 0:
        raise DegenerateSpectrumError(
            "Feature spectrum is undefined: centering left zero total variance "
            f"for X{tuple(Xs.shape)}."
        )

    proportions = variances / total_variance
    positive = proportions[proportions > 0]
    effective_rank = float(np.exp(-np.sum(positive * np.log(positive))))
    participation_ratio = float(1.0 / np.sum(proportions**2))
    pc1_variance_ratio = float(proportions[0])
    pc10_variance_ratio = float(proportions[:10].sum())

    effective_dim = min(Xs.shape[1], Xs.shape[0] - 1)
    if effective_dim <= 1:
        spectral_anisotropy = 0.0
    else:
        spectral_anisotropy = float(
            np.clip(
                (effective_dim * pc1_variance_ratio - 1.0) / (effective_dim - 1.0),
                0.0,
                1.0,
            )
        )

    return {
        "effective_rank": effective_rank,
        "participation_ratio": participation_ratio,
        "pc1_variance_ratio": pc1_variance_ratio,
        "pc10_variance_ratio": pc10_variance_ratio,
        "spectral_anisotropy": spectral_anisotropy,
    }


def _drop_duplicate_rows(X: torch.Tensor) -> torch.Tensor:
    """Keep the first of each set of identical rows, in the original order.

    Distance-based estimators divide by nearest-neighbor distances, which duplicates make zero.
    """
    _, first = np.unique(X.cpu().numpy(), axis=0, return_index=True)
    if len(first) < len(X):
        logger.info(
            "[intrinsic-dim] dropped %d duplicate rows before estimation.", len(X) - len(first)
        )
        return X[np.sort(first)]
    return X


def compute_intrinsic_dim(
    X: np.ndarray,
    estimators: list[str],
    device: str | torch.device | None = None,
    max_samples: int | None = 10_000,
    seed: int = 0,
) -> dict[str, float]:
    """Compute intrinsic dimension of X for each requested estimator.

    Args:
        X: Feature matrix of shape ``(n_samples, n_features)``.
        estimators: Names of torchid global estimators (see
            ``SUPPORTED_ESTIMATORS``).
        device: Torch device; ``"auto"`` or ``None`` selects CUDA, MPS, or CPU in that order.
        max_samples: Cap row count via random subsampling for speed/memory.
            ``None`` disables subsampling.
        seed: RNG seed for subsampling determinism.

    Returns:
        Mapping ``{estimator_name: dimension}``.  Estimator-internal
        exceptions propagate rather than becoming NaN.

    Raises:
        ValueError: If the input or device is invalid, or explicit CUDA is unavailable.
    """
    if X.ndim != 2:
        raise ValueError(f"X must be 2D, got shape {X.shape}")
    _validate_max_samples(max_samples)
    if not estimators:
        return {}

    dev = resolve_device("auto" if device is None else device)
    Xs = _subsample(X, max_samples, seed)
    X_raw = torch.from_numpy(np.ascontiguousarray(Xs)).to(dev, dtype=torch.float32)
    X_unique: torch.Tensor | None = None

    out: dict[str, float] = {}
    for name in estimators:
        cls = _load_estimator(name)
        if name in _NON_DISTANCE_ESTIMATORS:
            X_est = X_raw
        else:
            if X_unique is None:
                X_unique = _drop_duplicate_rows(X_raw)
            if len(X_unique) < 3:
                raise DegenerateManifoldError(
                    f"[intrinsic-dim] {name} requires at least 3 distinct samples, "
                    f"got {len(X_unique)} from X{tuple(X_raw.shape)}."
                )
            X_est = X_unique
        # torchid's MiND_ML defaults to D=10, clamping estimates on higher-dimensional embeddings.
        est_kwargs = {"D": X_est.shape[1]} if name == "MiND_ML" else {}
        est: Any = cls(**est_kwargs).fit(X_est)
        value = float(est.dimension_)
        if not np.isfinite(value):
            raise DegenerateManifoldError(
                f"[intrinsic-dim] {name} returned non-finite dimension ({value}) on "
                f"X{tuple(X_est.shape)}. Investigate before writing this to the CSV."
            )
        out[name] = value
    return out
