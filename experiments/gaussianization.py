"""Post-hoc embedding transforms, including the Gaussianization of arXiv:2611.38700.

Mühlematter et al., "From Frozen Features to Gaussian Token Spaces: Gradient-Free Kernel Prediction
for Earth Observation", map frozen features to a near-isotropic Gaussian with z-scoring, PCA
whitening, marginal Gaussianization (empirical CDF then inverse normal CDF) and a radial correction
that matches the norms to a chi distribution. Each transform here is fit on training features only
and returns a function applied unchanged to every split.
"""

from collections.abc import Callable

import numpy as np
from scipy.stats import chi, norm

Transform = Callable[[np.ndarray], np.ndarray]
Fitter = Callable[[np.ndarray], Transform]

KNOTS = 1025
CDF_EPS = 1e-4
MAX_WHITENED_DIM = 768


def l2_normalize(features: np.ndarray) -> np.ndarray:
    """Scale each row to unit L2 norm."""
    return features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)


def fit_identity(_features: np.ndarray) -> Transform:
    """Return the identity transform."""
    return lambda features: features


def fit_l2(_features: np.ndarray) -> Transform:
    """Return row-wise L2 normalization, which needs no statistics."""
    return l2_normalize


def fit_zscore(features: np.ndarray) -> Transform:
    """Standardize each dimension with the training mean and variance."""
    mean = features.mean(0)
    std = np.sqrt(features.var(0) + 1e-6)
    return lambda x: (x - mean) / std


def fit_whiten(features: np.ndarray) -> Transform:
    """Project onto the leading principal components and scale each to unit variance."""
    mean = features.mean(0)
    eigvals, eigvecs = np.linalg.eigh(np.cov((features - mean).T))
    order = np.argsort(eigvals)[::-1]
    eigvals, eigvecs = eigvals[order], eigvecs[:, order]
    kept = int(np.sum(eigvals > 1e-6 * eigvals[0]))
    dim = min(MAX_WHITENED_DIM, kept, len(features) - 1)
    projection = eigvecs[:, :dim] / np.sqrt(eigvals[:dim])
    return lambda x: (x - mean) @ projection


def _empirical_cdf(knots: np.ndarray, values: np.ndarray) -> np.ndarray:
    levels = np.linspace(0, 1, KNOTS)
    return np.clip(np.interp(values, knots, levels), CDF_EPS, 1 - CDF_EPS)


def fit_marginal_gaussianization(features: np.ndarray) -> Transform:
    """Map each dimension through its training CDF and the inverse standard normal CDF."""
    knots = np.quantile(features, np.linspace(0, 1, KNOTS), axis=0)

    def apply(x: np.ndarray) -> np.ndarray:
        columns = [norm.ppf(_empirical_cdf(knots[:, j], x[:, j])) for j in range(x.shape[1])]
        return np.stack(columns, axis=1)

    return apply


def fit_radial_correction(features: np.ndarray) -> Transform:
    """Keep directions and map norms onto the chi distribution with the feature dimension."""
    dim = features.shape[1]
    knots = np.quantile(np.linalg.norm(features, axis=1), np.linspace(0, 1, KNOTS))

    def apply(x: np.ndarray) -> np.ndarray:
        radius = np.linalg.norm(x, axis=1, keepdims=True)
        return x / np.maximum(radius, 1e-12) * chi.ppf(_empirical_cdf(knots, radius), df=dim)

    return apply


def chain(*fitters: Fitter) -> Fitter:
    """Fit ``fitters`` in sequence, each on the output of the previous one."""

    def fit(features: np.ndarray) -> Transform:
        transforms = []
        for fitter in fitters:
            transform = fitter(features)
            features = transform(features)
            transforms.append(transform)

        def apply(x: np.ndarray) -> np.ndarray:
            for transform in transforms:
                x = transform(x)
            return x

        return apply

    return fit


TRANSFORMS: dict[str, Fitter] = {
    "raw": fit_identity,
    "zscore": fit_zscore,
    "l2": fit_l2,
    "whiten": chain(fit_zscore, fit_whiten),
    "gauss": chain(fit_zscore, fit_whiten, fit_marginal_gaussianization, fit_radial_correction),
    "gauss_rewhiten": chain(
        fit_zscore, fit_whiten, fit_marginal_gaussianization, fit_whiten, fit_radial_correction
    ),
    "l2_gauss": chain(
        fit_l2, fit_zscore, fit_whiten, fit_marginal_gaussianization, fit_radial_correction
    ),
}
