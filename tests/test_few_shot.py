"""Balanced few-shot training sets and C selection inside an episode."""

from typing import cast
from unittest import mock

import numpy as np
import pytest
from sklearn.model_selection import StratifiedKFold

from geo_eval_harness.config.run import RunConfig
from geo_eval_harness.few_shot import few_shot_indices
from geo_eval_harness.linear import LogisticRegression
from geo_eval_harness.main import (
    ResultMetadata,
    evaluate_few_shot_episode,
    plan_few_shot_episodes,
    select_few_shot_c,
)
from geo_eval_harness.resume import DatasetRunPlan
from geo_eval_harness.utils import FeatureSplit, FeatureSplits

LABELS = np.array([2, 0, 1, 0, 2, 1, 0, 2, 1, 0, 2, 2])


def test_episode_draws_every_class_equally_repeatably_and_nested() -> None:
    small = few_shot_indices(LABELS, 1, episode_seed=3, num_classes=3)
    large = few_shot_indices(LABELS, 3, episode_seed=3, num_classes=3)

    assert np.bincount(LABELS[large]).tolist() == [3, 3, 3]
    np.testing.assert_array_equal(large, few_shot_indices(LABELS, 3, 3, num_classes=3))
    assert set(small) <= set(large)
    assert any(
        not np.array_equal(large, few_shot_indices(LABELS, 3, seed, num_classes=3))
        for seed in range(4, 8)
    )


@pytest.mark.parametrize(
    ("labels", "shots", "num_classes", "message"),
    [
        (LABELS, 4, 3, r"classes \[1\] have fewer"),
        (LABELS, 1, 4, r"classes \[3\] have fewer"),
        (LABELS, 0, 3, "shots must be positive"),
        (LABELS.reshape(3, 4), 1, 3, "single-label"),
        (LABELS, 1, 2, r"labels must lie in \[0, 2\)"),
    ],
)
def test_episode_rejects_invalid_requests(
    labels: np.ndarray, shots: int, num_classes: int, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        few_shot_indices(labels, shots, episode_seed=0, num_classes=num_classes)


CPU_CFG = RunConfig.model_validate(
    {"model": {"name": "rcf"}, "datasets": ["m-eurosat"], "runtime": {"device": "cpu"}}
)


def _separable(n_per_class: int, seed: int = 0) -> FeatureSplit[np.ndarray]:
    labels = np.repeat([0, 1], n_per_class)
    noise = np.random.default_rng(seed).standard_normal((2 * n_per_class, 2))
    return FeatureSplit((0.1 * noise + 4 * labels[:, None]).astype(np.float32), labels)


def test_cross_validation_accuracy_ties_go_to_the_smallest_c() -> None:
    c = select_few_shot_c(_separable(4), [1e2, 1.0, 1e-2], CPU_CFG, shots=4, episode_seed=0)

    assert c == 1e-2


@pytest.mark.parametrize("shots", [1, 2])
def test_episode_results_do_not_depend_on_the_feature_scale(shots: int) -> None:
    train, test = _separable(shots), _separable(4, seed=1)

    def run(scale: float) -> tuple[float, float, float]:
        episode = FeatureSplits(
            FeatureSplit(train.features * scale, train.labels),
            FeatureSplit(test.features[:0], test.labels[:0]),
            FeatureSplit(test.features * scale, test.labels),
        )
        metric, _, _, c, calibration = evaluate_few_shot_episode(
            episode, [1e-2, 1.0, 1e2], CPU_CFG, shots=shots, episode_seed=0
        )
        return metric, c, calibration["ece"]

    assert run(1e3) == pytest.approx(run(1.0))


@pytest.mark.parametrize("feature_standardize", [False, True])
def test_few_shot_cv_fits_preprocessing_inside_each_fold(*, feature_standardize: bool) -> None:
    """Perturbing a fold's held-out features must not alter that fold's training features."""
    cfg = RunConfig.model_validate(
        {
            "model": {"name": "rcf"},
            "datasets": ["m-eurosat"],
            "runtime": {"device": "cpu"},
            "classification": {"feature_standardize": feature_standardize},
        }
    )
    train, test = _separable(2, seed=0), _separable(4, seed=1)
    _, held_idx = next(
        StratifiedKFold(n_splits=2, shuffle=True, random_state=0).split(
            train.features, train.labels
        )
    )

    def first_fold_fit_features(features: np.ndarray) -> np.ndarray:
        seen: list[np.ndarray] = []
        orig_fit = LogisticRegression.fit

        def record_fit(self, X, y):
            seen.append(X.numpy().copy())
            return orig_fit(self, X, y)

        episode = FeatureSplits(
            FeatureSplit(features, train.labels),
            FeatureSplit(test.features[:0], test.labels[:0]),
            test,
        )
        with mock.patch.object(LogisticRegression, "fit", record_fit):
            evaluate_few_shot_episode(episode, [1.0], cfg, shots=2, episode_seed=0)
        return seen[0]

    perturbed = train.features.copy()
    perturbed[held_idx] = perturbed[held_idx] * 100.0 + 500.0
    np.testing.assert_array_equal(
        first_fold_fit_features(train.features),
        first_fold_fit_features(perturbed),
    )


def test_runs_without_few_shot_episodes_never_read_the_labels() -> None:
    plan = DatasetRunPlan(
        metric_name="micro_mAP",
        skip_dataset=False,
        skip_knn=False,
        skip_linear=False,
        skip_id=True,
        skip_profile=True,
    )
    common_meta = cast("ResultMetadata", {"dataset": "m-bigearthnet", "num_classes": 3})

    assert plan_few_shot_episodes(np.ones((4, 3), dtype=np.int64), plan, common_meta) == {}
