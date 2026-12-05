"""Regression test: a diverged candidate C must not crash the whole C sweep."""

from unittest import mock

import numpy as np
import pytest
import torch
from sklearn.metrics import average_precision_score

from geo_eval_harness.calibration import compute_calibration_metrics
from geo_eval_harness.config.run import RunConfig
from geo_eval_harness.main import LinearProbeDivergedError, evaluate_logistic
from geo_eval_harness.utils import FeatureSplit, FeatureSplits


@pytest.fixture
def feature_splits() -> FeatureSplits[np.ndarray]:
    rng = np.random.default_rng(0)
    splits = [
        FeatureSplit(
            rng.normal(size=(n, 4)).astype(np.float32),
            rng.integers(0, 2, size=(n, 3)).astype(np.float32),
        )
        for n in (16, 8, 8)
    ]
    return FeatureSplits(*splits)


@pytest.fixture
def probe_config() -> RunConfig:
    return RunConfig.model_validate(
        {
            "model": {"name": "rcf"},
            "datasets": ["m-eurosat"],
            "runtime": {"device": "cpu"},
            "classification": {
                "bootstrap_samples": 5,
                "linear": {"refit_train_val": False},
                "calibration": {"temp_scale": False},
            },
        }
    )


class _StubModel:
    """Simulate divergence only at C=1."""

    def __init__(self, C, **kwargs):
        del kwargs
        self._c = C
        self._n_classes = 3

    def fit(self, x, y):
        del x
        self._multi_label = y.ndim == 2
        self.classes_ = np.arange(self._n_classes)

    def predict_proba(self, x):
        n = x.shape[0]
        if self._c == 1.0:
            return np.full((n, self._n_classes), np.nan, dtype=np.float32)
        rng = np.random.default_rng(int(self._c * 1000) % 2**31)
        return rng.uniform(size=(n, self._n_classes)).astype(np.float32)

    def decision_function(self, x):
        return self.predict_proba(x)

    def predict(self, x):
        probs = self.predict_proba(x)
        if self._multi_label:
            return (probs > 0.5).astype(np.int64)
        return self.classes_[probs.argmax(axis=1)]


def test_nan_candidate_c_does_not_crash_sweep(
    feature_splits: FeatureSplits[np.ndarray], probe_config: RunConfig
) -> None:
    with mock.patch("geo_eval_harness.main.LogisticRegression", _StubModel):
        metric, lo, hi, best_c, calibration, calibration_ts = evaluate_logistic(
            feature_splits,
            c_values=[0.1, 1.0, 10.0],
            cfg=probe_config,
        )

    expected_c = max(
        (0.1, 10.0),
        key=lambda c: average_precision_score(
            feature_splits.val.labels,
            _StubModel(c).predict_proba(feature_splits.val.features),
            average="micro",
        ),
    )
    assert best_c == expected_c
    assert metric == pytest.approx(
        average_precision_score(
            feature_splits.test.labels,
            _StubModel(expected_c).predict_proba(feature_splits.test.features),
            average="micro",
        )
    )
    assert 0 <= lo <= hi <= 1
    assert set(calibration) == {"ece", "rms_ce", "mce"}
    assert all(value is None for value in calibration_ts.values())


class _AlwaysDivergesModel(_StubModel):
    def predict_proba(self, x):
        return np.full((x.shape[0], self._n_classes), np.nan, dtype=np.float32)


@pytest.mark.parametrize("multi_label", [False, True])
def test_total_divergence_raises_named_error_not_bare_assert(
    feature_splits: FeatureSplits[np.ndarray], probe_config: RunConfig, *, multi_label: bool
) -> None:
    """A dedicated error lets the runner skip failed probes without hiding unrelated failures."""
    if not multi_label:
        for split in (feature_splits.train, feature_splits.val, feature_splits.test):
            split.labels = split.labels.argmax(axis=1)
    with (
        mock.patch("geo_eval_harness.main.LogisticRegression", _AlwaysDivergesModel),
        pytest.raises(LinearProbeDivergedError),
    ):
        evaluate_logistic(
            feature_splits,
            c_values=[0.1, 1.0, 10.0],
            cfg=probe_config,
        )


def test_unexpected_fit_errors_are_not_treated_as_divergence(
    feature_splits: FeatureSplits[np.ndarray], probe_config: RunConfig
) -> None:
    error = ValueError("invalid feature implementation")
    with (
        mock.patch("geo_eval_harness.main.LogisticRegression", _StubModel),
        mock.patch.object(_StubModel, "fit", side_effect=error),
        pytest.raises(ValueError, match="invalid feature implementation") as caught,
    ):
        evaluate_logistic(feature_splits, c_values=[0.1, 1.0], cfg=probe_config)
    assert caught.value is error


def test_refit_divergence_rejects_test_scores(
    feature_splits: FeatureSplits[np.ndarray], probe_config: RunConfig
) -> None:
    probe_config.classification.linear.refit_train_val = True

    class RefitDiverges(_StubModel):
        def fit(self, x, y):
            self._refit = len(x) > len(feature_splits.train.features)

        def predict_proba(self, x):
            if self._refit:
                return np.full((len(x), self._n_classes), np.nan, dtype=np.float32)
            return super().predict_proba(x)

    with (
        mock.patch("geo_eval_harness.main.LogisticRegression", RefitDiverges),
        pytest.raises(LinearProbeDivergedError, match="refitted"),
    ):
        evaluate_logistic(feature_splits, c_values=[0.1], cfg=probe_config)


def test_multilabel_map_uses_logits_above_sigmoid_saturation(probe_config: RunConfig) -> None:
    """Float32 sigmoid saturates to 1.0 above ~16.64; mAP must rank by raw logits instead."""
    labels = np.array([[1, 0, 1], [0, 1, 0], [1, 1, 0], [0, 0, 1]], dtype=np.float32)
    features = labels.copy()
    splits = FeatureSplits(
        FeatureSplit(features, labels),
        FeatureSplit(features, labels),
        FeatureSplit(features, labels),
    )

    class SaturatedLogitProbe(_StubModel):
        def decision_function(self, x):
            arr = x.numpy()
            if self._c == 10.0:
                return np.where(arr > 0.5, 20.0, 18.0).astype(np.float32)
            # Unsaturated scores that outrank all-1.0 ties on val, but trail perfect ranking.
            return np.where(arr > 0.5, 0.5, 0.0).astype(np.float32) - np.array(
                [[0.0, 0.0, 0.6], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                dtype=np.float32,
            )

        def predict_proba(self, x):
            return torch.sigmoid(torch.from_numpy(self.decision_function(x))).numpy()

    saturated_probs = SaturatedLogitProbe(10.0).predict_proba(torch.from_numpy(features))
    assert np.all(saturated_probs == 1.0)

    with mock.patch("geo_eval_harness.main.LogisticRegression", SaturatedLogitProbe):
        metric, lo, hi, best_c, calibration, _ = evaluate_logistic(
            splits, c_values=[0.1, 10.0], cfg=probe_config
        )

    assert best_c == 10.0
    assert (metric, lo, hi) == pytest.approx((1.0, 1.0, 1.0))
    expected_cal = compute_calibration_metrics(
        labels,
        saturated_probs,
        multi_label=True,
        n_bins=probe_config.classification.calibration.n_bins_linear,
    )
    assert calibration == pytest.approx(expected_cal)
