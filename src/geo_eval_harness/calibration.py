"""Calibration metrics for classification probes.

Report ECE (L1), RMS calibration error (L2), and maximum calibration error (MCE).
Single-label probes also report how well low confidence ranks their errors.
Linear probes also support single-parameter temperature scaling (Guo et al., 2017).
"""

from typing import Literal

import numpy as np
import torch
from torchmetrics.classification import BinaryCalibrationError

_NORMS: tuple[Literal["l1", "l2", "max"], ...] = ("l1", "l2", "max")
_KEYS: dict[str, str] = {"l1": "ece", "l2": "rms_ce", "max": "mce"}

#: Keys of :func:`error_ranking_metrics`, each written as its own result row.
ERROR_RANKING_METRICS = ("error_auroc", "augrc")


def compute_calibration_metrics(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    *,
    multi_label: bool,
    n_bins: int = 15,
    class_labels: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute calibration metrics from class probabilities.

    Args:
        y_true: For single-label, integer class labels of shape ``(N,)``.
            For multi-label, binary indicators of shape ``(N, C)``.
        y_proba: Predicted probabilities of shape ``(N, C)``. For
            multi-label these are per-label sigmoid probabilities (not
            required to sum to 1).
        multi_label: Whether the task is multi-label.
        n_bins: Number of bins used by torchmetrics calibration error.
        class_labels: Single-label class IDs in probability-column order.
            ``None`` means columns already correspond to ``0..C-1``.

    Returns:
        Dict with keys ``ece`` (L1), ``rms_ce`` (L2), ``mce`` (max).
        Multi-label values are macro-averaged over labels with both positive and negative examples.
        Single-label results add the keys of :func:`error_ranking_metrics`.
    """
    probs = torch.as_tensor(y_proba, dtype=torch.float32)
    targets = torch.as_tensor(y_true, dtype=torch.long)

    if multi_label:
        per_class: dict[str, list[float]] = {key: [] for key in _KEYS.values()}
        for c in range(probs.shape[1]):
            t_c = targets[:, c]
            if t_c.min() == t_c.max():
                continue
            p_c = probs[:, c].clamp(0.0, 1.0)
            for norm in _NORMS:
                metric = BinaryCalibrationError(n_bins=n_bins, norm=norm)
                per_class[_KEYS[norm]].append(float(metric(p_c, t_c).item()))
        return {
            key: (float(np.mean(vals)) if vals else float("nan")) for key, vals in per_class.items()
        }

    # Float32 rounding can leave probability rows slightly off a sum of one.
    probs = probs / probs.sum(dim=1, keepdim=True).clamp_min(1e-12)
    confidence, predictions = probs.max(dim=1)
    if class_labels is not None:
        classes = torch.as_tensor(class_labels, dtype=torch.long)
        if classes.ndim != 1 or len(classes) != probs.shape[1]:
            raise ValueError("class_labels must name every probability column.")
        predictions = classes[predictions]
    correct = (predictions == targets).long()
    out: dict[str, float] = {}
    for norm in _NORMS:
        metric = BinaryCalibrationError(n_bins=n_bins, norm=norm)
        out[_KEYS[norm]] = float(metric(confidence, correct).item())
    return out | error_ranking_metrics(confidence.numpy(), correct.bool().numpy())


def fit_temperature(
    logits: np.ndarray,
    y_true: np.ndarray,
    *,
    multi_label: bool,
    max_iter: int = 100,
    class_labels: np.ndarray | None = None,
) -> float:
    """Fit a single temperature ``T`` by minimizing held-out negative log-likelihood.

    Use ``T = exp(log_T)`` to keep temperature positive with an unconstrained optimizer.
    This follows Guo et al. (2017), "On Calibration of Modern Neural Networks".

    Args:
        logits: Raw scores of shape ``(N, C)``.
        y_true: Integer class labels ``(N,)`` (single-label) or binary
            indicators ``(N, C)`` (multi-label).
        multi_label: Whether to fit T against per-label BCE (sigmoid) or
            multi-class NLL (softmax).
        max_iter: LBFGS iterations.
        class_labels: Single-label class IDs in logit-column order.
            ``None`` means targets already index the logit columns.

    Returns:
        Fitted temperature ``T > 0``. ``T > 1`` means the raw model was
        overconfident; ``T < 1`` underconfident.
    """
    z = torch.as_tensor(logits, dtype=torch.float64)
    log_T = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_T], lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe")

    if multi_label:
        y = torch.as_tensor(y_true, dtype=torch.float64)
        loss_fn: torch.nn.Module = torch.nn.BCEWithLogitsLoss()
    else:
        y = torch.as_tensor(y_true, dtype=torch.long)
        if class_labels is not None:
            classes = torch.as_tensor(class_labels, dtype=torch.long)
            if classes.ndim != 1 or len(classes) != z.shape[1]:
                raise ValueError("class_labels must name every logit column.")
            matches = y[:, None] == classes
            if not matches.any(dim=1).all():
                raise ValueError(
                    "Temperature scaling requires validation classes present in training."
                )
            y = matches.long().argmax(dim=1)
        loss_fn = torch.nn.CrossEntropyLoss()

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = loss_fn(z / log_T.exp(), y)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_T.exp().item())


def apply_temperature(logits: np.ndarray, temperature: float, *, multi_label: bool) -> np.ndarray:
    """Convert logits to probabilities at the given temperature."""
    z = torch.as_tensor(logits, dtype=torch.float32) / float(temperature)
    if multi_label:
        return torch.sigmoid(z).numpy()
    return torch.softmax(z, dim=1).numpy()


def error_ranking_metrics(confidence: np.ndarray, correct: np.ndarray) -> dict[str, float]:
    """Measure how well low confidence ranks a probe's misclassified samples.

    Unlike calibration error, both values depend only on the order of the confidences. Tied
    confidences share their average rank.

    Args:
        confidence: Probability of the predicted class, shape ``(N,)``.
        correct: Whether each prediction is correct, shape ``(N,)``.

    Returns:
        Dict with keys ``error_auroc`` and ``augrc``. ``error_auroc`` is the AUROC of
        ``1 - confidence`` for detecting misclassified samples (Hendrycks & Gimpel, 2017): 0.5 is a
        random order, 1.0 ranks every error below every correct prediction, and it is NaN when
        the predictions are all correct or all wrong. ``augrc`` is the area under the generalized
        risk-coverage curve (Traub et al., 2024), the mean over coverage of the share of all
        samples that are both kept and misclassified; lower is better. With error rate ``e`` it
        equals ``(1 - error_auroc) * e * (1 - e) + e**2 / 2 + e / (2 * N)``.

    Raises:
        ValueError: If the inputs are not 1-D arrays of one non-zero length.
    """
    if confidence.ndim != 1 or confidence.shape != correct.shape or not confidence.size:
        raise ValueError(
            "confidence and correct must be 1-D arrays of one non-zero length; "
            f"got shapes {confidence.shape} and {correct.shape}"
        )
    wrong = ~correct.astype(bool)
    n, n_wrong = len(wrong), int(wrong.sum())
    # Rank 1 is the most confident sample; a tie group shares the mean of its ranks.
    _, group, counts = np.unique(-confidence, return_inverse=True, return_counts=True)
    rank = (np.cumsum(counts) - (counts - 1) / 2)[group]
    wrong_rank_sum = float(rank[wrong].sum())
    error_auroc = float("nan")
    if 0 < n_wrong < n:
        error_auroc = (wrong_rank_sum - n_wrong * (n_wrong + 1) / 2) / (n_wrong * (n - n_wrong))
    return {
        "error_auroc": error_auroc,
        "augrc": (n_wrong * (n + 1) - wrong_rank_sum) / n**2,
    }
