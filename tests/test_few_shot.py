"""Balanced few-shot training sets and C selection inside an episode."""

from typing import cast

import numpy as np
import pytest

from geo_eval_harness.config.run import RunConfig
from geo_eval_harness.few_shot import few_shot_indices
from geo_eval_harness.main import ResultMetadata, evaluate_few_shot, select_few_shot_c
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


def test_cross_validation_breaks_accuracy_ties_by_held_out_log_loss() -> None:
    labels = np.repeat([0, 1], 4)
    noise = np.random.default_rng(0).standard_normal((8, 2))
    features = (0.1 * noise + 4 * labels[:, None]).astype(np.float32)
    cfg = RunConfig.model_validate(
        {"model": {"name": "rcf"}, "datasets": ["m-eurosat"], "runtime": {"device": "cpu"}}
    )

    c = select_few_shot_c(
        FeatureSplit(features, labels), [1e-2, 1.0, 1e2], cfg, shots=4, episode_seed=0
    )

    # Every candidate separates the held-out examples; the largest C is the most confident.
    assert c == 1e2


def test_runs_without_few_shot_episodes_never_read_the_labels() -> None:
    multilabel = FeatureSplit(np.zeros((4, 2), dtype=np.float32), np.ones((4, 3), dtype=np.int64))
    splits = FeatureSplits(multilabel, multilabel, multilabel)
    plan = DatasetRunPlan(
        metric_name="micro_mAP",
        skip_dataset=False,
        skip_knn=False,
        skip_linear=False,
        skip_id=True,
        skip_profile=True,
    )
    cfg = RunConfig.model_validate({"model": {"name": "rcf"}, "datasets": ["m-eurosat"]})
    common_meta = cast("ResultMetadata", {"dataset": "m-bigearthnet", "num_classes": 3})

    assert list(evaluate_few_shot(splits, [1.0], cfg, plan, common_meta)) == []
