"""Unit tests for the shared model input-size helpers."""

import pytest
import torch

from geo_eval_harness.models._image_size import resize_to_square


def test_resize_to_square_none_is_noop() -> None:
    x = torch.zeros(2, 3, 16, 16)
    out = resize_to_square(x, size=None)
    assert out is x


@pytest.mark.parametrize(
    ("in_hw", "size"),
    [
        (32, 32),
        (16, 32),
        (64, 32),
    ],
)
def test_resize_to_square(in_hw: int, size: int) -> None:
    x = torch.rand(2, 3, in_hw, in_hw, generator=torch.Generator().manual_seed(0))
    out = resize_to_square(x, size=size)
    expected = torch.nn.functional.interpolate(
        x, size=(size, size), mode="bilinear", align_corners=False
    )
    torch.testing.assert_close(out, expected)
    if in_hw == size:
        assert out is x
