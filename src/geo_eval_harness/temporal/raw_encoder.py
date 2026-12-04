"""A parameter-free series encoder: scaled raw bands plus a validity channel per frame.

It is the input of the from-scratch baseline, which trains the same aggregators and decoders as
the frozen-encoder protocol directly on composited bands. Each band gets a fixed affine map
``value * scale + offset`` chosen from its :class:`~geo_eval_harness.bands.BandSpec` so that every
band lands on a comparable, roughly unit range without statistics fitted to any split:

- Optical bands without a declared unit (Sentinel-2 L1C/L2A digital numbers): ``value / 10000``,
  the reflectance quantification of the Sentinel-2 products.
- ``landsat_c2_l2_dn``: ``value * 2.75e-5 - 0.2``, the Landsat Collection 2 Level-2 surface
  reflectance scaling.
- ``db`` (SAR backscatter in decibels, or a dB ratio): ``(value + 25) / 25``, which maps the usual
  -25 dB to 0 dB backscatter range onto 0 to 1.
- ``linear_power`` (SAR backscatter as a power ratio): passed through unchanged; it already lies
  mostly in 0 to 1.

Any other band (an undeclared non-optical band such as elevation) is rejected.
"""

from collections.abc import Sequence

import torch
from torch import nn

from geo_eval_harness.bands import BandSpec

_OPTICAL_DN_SCALE = 1e-4
_LANDSAT_C2_L2_SCALE = 2.75e-5
_LANDSAT_C2_L2_OFFSET = -0.2
_DB_OFFSET = 25.0
_DB_SCALE = 25.0


def band_affine(spec: BandSpec) -> tuple[float, float]:
    """Return the ``(scale, offset)`` that maps a band's raw values to a unit-like range.

    Args:
        spec: The band's metadata; its ``unit`` and ``wavelength_um`` select the rule listed in
            the module docstring.

    Returns:
        The scale and offset of ``value * scale + offset``.

    Raises:
        ValueError: If no fixed scaling is defined for the band.
    """
    if spec.unit == "db":
        return 1 / _DB_SCALE, _DB_OFFSET / _DB_SCALE
    if spec.unit == "linear_power":
        return 1.0, 0.0
    if spec.unit == "landsat_c2_l2_dn":
        return _LANDSAT_C2_L2_SCALE, _LANDSAT_C2_L2_OFFSET
    if spec.unit is None and spec.wavelength_um is not None:
        return _OPTICAL_DN_SCALE, 0.0
    raise ValueError(
        f"No raw-band scaling for {spec.sensor} band {spec.name!r} with unit {spec.unit!r}."
    )


class RawBandsEncoder(nn.Module):
    """Encode a series as its scaled bands plus one validity channel per frame.

    Implements :class:`~geo_eval_harness.temporal.encoding.SeriesEncoder` without parameters.
    The output keeps one map per input frame at the input resolution: channels ``0..C-1`` hold
    the scaled bands and channel ``C`` holds 1 where the pixel is valid and 0 elsewhere. Invalid
    frames and pixels are zero in every channel.

    Args:
        bands: Metadata of the ``C`` input bands, in channel order.

    Raises:
        ValueError: If ``bands`` is empty or a band has no fixed scaling (see
            :func:`band_affine`).
    """

    fuses_time = False
    scale: torch.Tensor
    offset: torch.Tensor

    def __init__(self, bands: Sequence[BandSpec]) -> None:
        super().__init__()
        if not bands:
            raise ValueError("RawBandsEncoder needs at least one band.")
        scale, offset = zip(*(band_affine(spec) for spec in bands), strict=True)
        self.register_buffer("scale", torch.tensor(scale).view(-1, 1, 1), persistent=False)
        self.register_buffer("offset", torch.tensor(offset).view(-1, 1, 1), persistent=False)
        self.embed_dim = len(bands) + 1

    def encode_series(
        self,
        frames: torch.Tensor,
        *,
        doy: torch.Tensor,  # noqa: ARG002 - raw bands carry no date channel
        year: torch.Tensor,  # noqa: ARG002 - raw bands carry no date channel
        frame_valid: torch.Tensor,
        pixel_valid: torch.Tensor | None,
    ) -> torch.Tensor:
        """Scale ``(B, T, C, H, W)`` frames and append their validity.

        Args:
            frames: Raw band values in the units the band metadata declares.
            doy: ``(B, T)`` day of year; unused.
            year: ``(B, T)`` calendar year; unused.
            frame_valid: ``(B, T)`` bool frame validity.
            pixel_valid: Optional ``(B, T, H, W)`` bool pixel validity, combined with
                ``frame_valid``.

        Returns:
            Float32 ``(B, T, C + 1, H, W)`` maps, zero wherever a frame or pixel is invalid.

        Raises:
            ValueError: If the shapes disagree with each other or with the band count.
        """
        bands = self.embed_dim - 1
        if frames.ndim != 5 or frames.shape[2] != bands:
            raise ValueError(f"frames must be (B, T, {bands}, H, W), got {tuple(frames.shape)}")
        batch, steps, _, height, width = frames.shape
        if frame_valid.shape != (batch, steps):
            raise ValueError(
                f"frame_valid must be ({batch}, {steps}), got {tuple(frame_valid.shape)}"
            )
        valid = frame_valid.to(frames.device, torch.bool)[:, :, None, None]
        if pixel_valid is not None:
            if pixel_valid.shape != (batch, steps, height, width):
                raise ValueError(
                    f"pixel_valid must be ({batch}, {steps}, {height}, {width}), got "
                    f"{tuple(pixel_valid.shape)}"
                )
            valid = valid & pixel_valid.to(frames.device, torch.bool)
        else:
            valid = valid.expand(batch, steps, height, width)
        valid = valid.unsqueeze(2)
        scaled = frames.float() * self.scale.to(frames.device) + self.offset.to(frames.device)
        encoded = torch.cat([scaled, valid.float()], dim=2)
        return encoded.masked_fill(~valid, 0.0)
