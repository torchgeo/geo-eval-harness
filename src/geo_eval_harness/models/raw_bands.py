"""Raw bands as a series encoder: the input of the from-scratch time-series baseline."""

from typing import ClassVar, override

import torch

from geo_eval_harness.datasets.base import BandSpec
from geo_eval_harness.temporal.raw_encoder import RawBandsEncoder

from ._normalization import NormalizationStrategy
from .interface import BenchModel


class RawBandsBenchModel(BenchModel):
    """Serve each frame's scaled raw bands plus a validity channel as its embedding.

    Wraps :class:`~geo_eval_harness.temporal.raw_encoder.RawBandsEncoder` for the run's bands,
    so a temporal run with ``encoder_mode: native`` trains its aggregator and decoder directly on
    the bands. The fixed per-band scaling replaces input normalization. The model has no
    parameters and encodes series only; snapshot probes are rejected.

    Args:
        bands: Metadata of the input bands, in channel order.
        normalization: Accepted for the common constructor signature; the fixed scaling of
            :func:`~geo_eval_harness.temporal.raw_encoder.band_affine` applies instead.
    """

    supports_series: ClassVar[bool] = True
    fuses_time: ClassVar[bool] = False
    handles_own_normalization = True
    fixed_normalization: ClassVar[NormalizationStrategy | None] = NormalizationStrategy.IDENTITY

    def __init__(
        self,
        bands: list[BandSpec],
        normalization: NormalizationStrategy | str = NormalizationStrategy.BANDSPEC_ZSCORE,
    ) -> None:
        super().__init__(bands=bands, normalization=normalization)
        self.encoder = RawBandsEncoder(self.bands)
        self.embed_dim = self.encoder.embed_dim

    def encode_series(
        self,
        frames: torch.Tensor,
        *,
        doy: torch.Tensor,
        year: torch.Tensor,
        frame_valid: torch.Tensor,
        pixel_valid: torch.Tensor | None,
    ) -> torch.Tensor:
        """Return ``(B, T, C + 1, H, W)`` scaled bands and validity; see ``RawBandsEncoder``."""
        return self.encoder.encode_series(
            frames, doy=doy, year=year, frame_valid=frame_valid, pixel_valid=pixel_valid
        )

    @override
    def _forward_patch_features(self, images: torch.Tensor) -> torch.Tensor:
        """Reject snapshot embedding; raw bands serve time-series runs only."""
        del images
        raise NotImplementedError(
            "raw_bands encodes time series only; use it in a temporal run with "
            "encoder_mode 'native'."
        )
