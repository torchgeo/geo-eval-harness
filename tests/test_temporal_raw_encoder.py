import pytest
import torch

from geo_eval_harness.bands import BandSpec
from geo_eval_harness.datasets.pastis import PASTIS
from geo_eval_harness.temporal import SeriesEncoder
from geo_eval_harness.temporal.raw_encoder import RawBandsEncoder, band_affine

S2 = BandSpec("s2", "b04", "B04", mean=0, std=1, min=0, max=1, wavelength_um=0.665)
VV = BandSpec("s1", "vv", "VV", mean=0, std=1, min=0, max=1, unit="db")


def _call(encoder, frames, frame_valid, pixel_valid=None):
    batch, steps = frame_valid.shape
    return encoder.encode_series(
        frames,
        doy=torch.ones(batch, steps, dtype=torch.long),
        year=torch.full((batch, steps), 2019),
        frame_valid=frame_valid,
        pixel_valid=pixel_valid,
    )


@pytest.mark.parametrize(
    ("unit", "raw", "expected"),
    [
        (None, 10000.0, 1.0),
        ("db", -25.0, 0.0),
        ("db", 0.0, 1.0),
        ("linear_power", 0.3, 0.3),
        ("landsat_c2_l2_dn", 10000.0, 0.075),
    ],
)
def test_band_affine_follows_the_declared_unit(unit, raw, expected):
    spec = BandSpec("x", "b", "B", mean=0, std=1, min=0, max=1, wavelength_um=0.5, unit=unit)
    scale, offset = band_affine(spec)
    assert raw * scale + offset == pytest.approx(expected)


def test_bands_without_a_fixed_scaling_are_rejected():
    elevation = BandSpec("dem", "elevation", "DEM", mean=0, std=1, min=0, max=1)
    with pytest.raises(ValueError, match="No raw-band scaling"):
        RawBandsEncoder([S2, elevation])


def test_every_pastis_band_has_a_scaling():
    encoder = RawBandsEncoder(PASTIS.bands)
    assert isinstance(encoder, SeriesEncoder)
    assert encoder.fuses_time is False
    assert encoder.embed_dim == len(PASTIS.bands) + 1
    assert not list(encoder.parameters())


def test_bands_are_scaled_and_invalid_frames_and_pixels_are_zero():
    encoder = RawBandsEncoder([S2, VV])
    frames = torch.empty(1, 3, 2, 2, 2)
    frames[:, :, 0] = 5000.0
    frames[:, :, 1] = -12.5
    frame_valid = torch.tensor([[True, False, True]])
    pixel_valid = torch.ones(1, 3, 2, 2, dtype=torch.bool)
    pixel_valid[0, 2, 0, 1] = False

    without_pixels = _call(encoder, frames, frame_valid)
    output = _call(encoder, frames, frame_valid, pixel_valid)

    assert output.shape == (1, 3, 3, 2, 2)
    assert output.dtype == torch.float32
    expected = torch.tensor([0.5, 0.5, 1.0])[:, None, None].expand(3, 2, 2)
    torch.testing.assert_close(output[0, 0], expected)
    assert not output[0, 1].any()
    assert not output[0, 2, :, 0, 1].any()
    torch.testing.assert_close(output[0, 2, :, 1, 1], torch.tensor([0.5, 0.5, 1.0]))
    torch.testing.assert_close(without_pixels[0, 2], expected)
    assert not without_pixels[0, 1].any()
