"""Temporal positional encodings shared by the learned temporal aggregators."""

import math
from typing import Literal, get_args, override

import torch
from torch import nn

type PositionalEncoding = Literal["none", "seq_index", "sinusoidal_doy"]

POSITIONAL_ENCODINGS: tuple[str, ...] = get_args(PositionalEncoding.__value__)

_DAYS_PER_YEAR = 365.25
# Annual harmonics above 16 (periods under about 23 days) are finer than typical revisit gaps.
_MAX_ANNUAL_HARMONIC = 16
_SEQ_INDEX_BASE = 10000.0


class TemporalPositionalEncoding(nn.Module):
    """Map frame dates or positions to ``(B, T, dim)`` encodings that are zero on invalid frames.

    ``seq_index`` is the standard Transformer sinusoid of the frame's slot index ``t``.
    ``sinusoidal_doy`` uses annual harmonics ``sin/cos(2 * pi * k * doy / 365.25)`` with ``k``
    cycling through ``1..16``, so December 31 and January 1 are neighbors; frames with ``doy <= 0``
    (padding) get zeros. ``none`` returns zeros.

    Args:
        dim: Encoding width, equal to the feature channels it is added to.
        mode: One of :data:`POSITIONAL_ENCODINGS`.
    """

    def __init__(self, dim: int, mode: PositionalEncoding) -> None:
        super().__init__()
        if mode not in POSITIONAL_ENCODINGS:
            raise ValueError(
                f"Unknown positional encoding {mode!r}; choose from {list(POSITIONAL_ENCODINGS)}"
            )
        if dim < 1:
            raise ValueError(f"Positional encoding width must be positive, got {dim}")
        self.dim = dim
        self.mode = mode

    @override
    def forward(self, doy: torch.Tensor, frame_valid: torch.Tensor) -> torch.Tensor:
        """Return float32 ``(B, T, dim)`` encodings for ``(B, T)`` dates and validity."""
        batch, steps = frame_valid.shape
        pairs = (self.dim + 1) // 2
        orders = torch.arange(pairs, device=doy.device, dtype=torch.float32)
        if self.mode == "seq_index":
            positions = torch.arange(steps, device=doy.device, dtype=torch.float32).expand(
                batch, steps
            )
            frequencies = torch.exp(orders * (-2.0 * math.log(_SEQ_INDEX_BASE) / self.dim))
            valid = frame_valid
        elif self.mode == "sinusoidal_doy":
            positions = doy.float()
            frequencies = (2.0 * math.pi / _DAYS_PER_YEAR) * (orders % _MAX_ANNUAL_HARMONIC + 1)
            valid = frame_valid & (doy > 0)
        else:
            return torch.zeros(batch, steps, self.dim, device=doy.device)
        angles = positions.unsqueeze(-1) * frequencies
        encoding = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(-2)[..., : self.dim]
        return encoding * valid.unsqueeze(-1)
