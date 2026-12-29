"""Balanced few-shot training sets and C selection inside an episode."""

from typing import cast

import numpy as np
import pytest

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


def test_every_probe_is_scaled_from_its_own_training_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fitted: list[np.ndarray] = []
    fit = LogisticRegression.fit

    def record(self: LogisticRegression, x, y) -> LogisticRegression:
        fitted.append(x.numpy())
        return fit(self, x, y)

    monkeypatch.setattr(LogisticRegression, "fit", record)
    train, test = _separable(4), _separable(4, seed=1)
    evaluate_few_shot_episode(
        FeatureSplits(train, FeatureSplit(test.features[:0], test.labels[:0]), test),
        [1.0],
        CPU_CFG,
        shots=4,
        episode_seed=0,
    )

    assert len(fitted) == 5  # four CV folds and the final probe
    for x in fitted:
        assert ((x - x.mean(axis=0)) ** 2).sum(axis=1).mean() == pytest.approx(1)


@pytest.mark.parametrize("shots", [1, 2])
def test_episode_results_do_not_depend_on_the_feature_scale(shots: int) -> None:
    train, test = _separable(shots), _separable(4, seed=1)

    def run(scale: float) -> tuple[float, float, float]:
        episode = FeatureSplits(
            FeatureSplit(train.features * scale, train.labels),
            FeatureSplit(test.features[:0], test.labels[:0]),
            FeatureSplit(test.features * scale, test.labels),
        )
        metric, _, _, c, calibration, _ = evaluate_few_shot_episode(
            episode, [1e-2, 1.0, 1e2], CPU_CFG, shots=shots, episode_seed=0
        )
        return metric, c, calibration["ece"]

    assert run(1e3) == pytest.approx(run(1.0))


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
