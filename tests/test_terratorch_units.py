"""Unit tests for terratorch_models helpers that don't need terratorch installed."""

import pytest
import torch

from geo_eval_harness.models.terratorch_models import _reduce_to_vec


def test_reduce_to_vec_4d_mean() -> None:
    x = torch.arange(2 * 8 * 4 * 4, dtype=torch.float32).reshape(2, 8, 4, 4)
    out = _reduce_to_vec(x, pool="mean")
    torch.testing.assert_close(out, x.mean(dim=(2, 3)))


def test_reduce_to_vec_4d_both_concatenates_mean_and_max() -> None:
    x = torch.arange(2 * 8 * 4 * 4, dtype=torch.float32).reshape(2, 8, 4, 4)
    out = _reduce_to_vec(x, pool="both")
    torch.testing.assert_close(out, torch.cat([x.mean(dim=(2, 3)), x.amax(dim=(2, 3))], dim=1))


@pytest.mark.parametrize("container", [list, tuple])
def test_reduce_to_vec_sequence_takes_last(container: type[list] | type[tuple]) -> None:
    a = torch.zeros(2, 8, 2, 2)
    b = torch.arange(2 * 8 * 2 * 2, dtype=torch.float32).reshape(2, 8, 2, 2)
    out = _reduce_to_vec(container([a, b]), pool="mean")
    torch.testing.assert_close(out, b.mean(dim=(2, 3)))


def test_reduce_to_vec_2d_passthrough() -> None:
    x = torch.zeros(2, 16)
    out = _reduce_to_vec(x, pool="mean")
    assert out is x
