"""The time-series sample contract shared by datasets, compositors, encoders, and aggregators."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class TemporalSeries:
    """One sample's acquisition series, in calendar order.

    Attributes:
        frames: ``(T, C, H, W)`` float imagery; invalid frames hold zeros.
        doy: ``(T,)`` long day of year (1-366) of each frame; 0 for padding.
        year: ``(T,)`` long calendar year of each frame; 0 for padding.
        frame_valid: ``(T,)`` bool, ``False`` for padded or fully invalid frames.
        mask: ``(H, W)`` long label map.
        pixel_valid: Optional ``(T, H, W)`` bool, ``False`` for cloudy or missing pixels.
    """

    frames: torch.Tensor
    doy: torch.Tensor
    year: torch.Tensor
    frame_valid: torch.Tensor
    mask: torch.Tensor
    pixel_valid: torch.Tensor | None = None

    def __post_init__(self) -> None:
        """Reject tensors whose shapes or dtypes disagree with the contract."""
        if self.frames.ndim != 4:
            raise ValueError(f"frames must be (T, C, H, W), got {tuple(self.frames.shape)}")
        steps, _, height, width = self.frames.shape
        for name in ("doy", "year", "frame_valid"):
            value = getattr(self, name)
            if value.shape != (steps,):
                raise ValueError(f"{name} must have shape ({steps},), got {tuple(value.shape)}")
        if self.doy.dtype != torch.long or self.year.dtype != torch.long:
            raise TypeError("doy and year must be torch.long")
        if self.frame_valid.dtype != torch.bool:
            raise TypeError("frame_valid must be torch.bool")
        if self.pixel_valid is not None and (
            self.pixel_valid.shape != (steps, height, width) or self.pixel_valid.dtype != torch.bool
        ):
            raise ValueError(f"pixel_valid must be a bool ({steps}, {height}, {width}) tensor")
        if self.mask.shape != (height, width):
            raise ValueError("mask must be (H, W) with the frames' spatial size")

    @property
    def steps(self) -> int:
        """Return the number of frames ``T``."""
        return self.frames.shape[0]


@dataclass(frozen=True)
class TemporalBatch:
    """A collated batch of series padded to the longest ``T``; fields gain a leading ``B``."""

    frames: torch.Tensor
    doy: torch.Tensor
    year: torch.Tensor
    frame_valid: torch.Tensor
    mask: torch.Tensor
    pixel_valid: torch.Tensor | None = None


def _pad_steps(value: torch.Tensor, steps: int) -> torch.Tensor:
    """Append zero (invalid) frames along dim 0 up to ``steps``."""
    missing = steps - value.shape[0]
    if not missing:
        return value
    return torch.cat([value, value.new_zeros((missing, *value.shape[1:]))])


def collate_series(samples: Sequence[TemporalSeries]) -> TemporalBatch:
    """Stack series of possibly different lengths, padding at the end with invalid frames.

    Raises:
        ValueError: If ``samples`` is empty or only some samples carry ``pixel_valid``.
    """
    if not samples:
        raise ValueError("Cannot collate an empty batch.")
    with_pixels = {s.pixel_valid is not None for s in samples}
    if len(with_pixels) != 1:
        raise ValueError("Either every sample or none must carry pixel_valid.")
    steps = max(s.steps for s in samples)
    pixel_valid = None
    if with_pixels == {True}:
        pixel_valid = torch.stack(
            [_pad_steps(s.pixel_valid, steps) for s in samples if s.pixel_valid is not None]
        )
    return TemporalBatch(
        frames=torch.stack([_pad_steps(s.frames, steps) for s in samples]),
        doy=torch.stack([_pad_steps(s.doy, steps) for s in samples]),
        year=torch.stack([_pad_steps(s.year, steps) for s in samples]),
        frame_valid=torch.stack([_pad_steps(s.frame_valid, steps) for s in samples]),
        mask=torch.stack([s.mask for s in samples]),
        pixel_valid=pixel_valid,
    )
