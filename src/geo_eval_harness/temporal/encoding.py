"""The encoder contract of temporal runs: series in, per-frame or native embedding maps out."""

from typing import Protocol, runtime_checkable

import torch


@runtime_checkable
class SeriesEncoder(Protocol):
    """A frozen encoder that reads a whole series in one call.

    Backbones that encode a series natively, and parameter-free encoders such as raw bands,
    implement this. Per-frame encoding of single-image backbones does not; the embedding store
    folds the time axis into the batch for those.
    """

    #: Channels ``D`` of each output map.
    embed_dim: int

    def encode_series(
        self,
        frames: torch.Tensor,
        *,
        doy: torch.Tensor,
        year: torch.Tensor,
        frame_valid: torch.Tensor,
        pixel_valid: torch.Tensor | None,
    ) -> torch.Tensor:
        """Encode ``(B, T, C, H, W)`` frames with ``(B, T)`` dates and validity.

        Returns:
            ``(B, T_out, D, h, w)`` embeddings. ``T_out`` is 1 for encoders that fuse time and
            ``T`` for encoders that keep one map per input frame.
        """
        ...
