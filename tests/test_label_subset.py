from itertools import pairwise

import numpy as np
import pytest

from geo_eval_harness.datasets.label_subset import (
    label_subset_indices,
    read_label_subset,
    write_label_subset,
)


def test_subset_is_deterministic_sorted_and_sized():
    first = label_subset_indices(1000, 0.3, seed=7)
    second = label_subset_indices(1000, 0.3, seed=7)

    np.testing.assert_array_equal(first, second)
    assert first.dtype == np.int64
    assert len(first) == 300
    assert np.all(np.diff(first) > 0)
    assert first.min() >= 0
    assert first.max() < 1000


def test_subsets_are_nested_across_ratios():
    ratios = [0.01, 0.05, 0.3, 0.75, 1.0]
    subsets = [set(label_subset_indices(433, ratio, seed=3).tolist()) for ratio in ratios]

    for smaller, larger in pairwise(subsets):
        assert smaller < larger
    assert subsets[-1] == set(range(433))


def test_different_seeds_select_different_subsets():
    assert not np.array_equal(
        label_subset_indices(1000, 0.1, seed=0), label_subset_indices(1000, 0.1, seed=1)
    )


def test_tiny_ratio_keeps_one_sample():
    assert len(label_subset_indices(50, 0.001, seed=0)) == 1


@pytest.mark.parametrize(
    ("n_train", "ratio", "message"),
    [(10, 0.0, "ratio"), (10, -0.1, "ratio"), (10, 1.5, "ratio"), (0, 0.5, "n_train")],
)
def test_rejects_invalid_arguments(n_train, ratio, message):
    with pytest.raises(ValueError, match=message):
        label_subset_indices(n_train, ratio, seed=0)


def test_subset_file_round_trip(tmp_path):
    path = tmp_path / "pastis_ratio0.3_seed7.txt"
    indices = label_subset_indices(200, 0.3, seed=7)

    write_label_subset(path, indices)
    write_label_subset(path, indices)

    np.testing.assert_array_equal(read_label_subset(path), indices)
    assert path.read_text().splitlines()[0] == str(indices[0])
    assert [p.name for p in tmp_path.iterdir()] == [path.name]


def test_read_rejects_malformed_file(tmp_path):
    path = tmp_path / "subset.txt"
    path.write_text("1\n-2\n")

    with pytest.raises(ValueError, match="non-negative integer"):
        read_label_subset(path)
