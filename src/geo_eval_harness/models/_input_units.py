"""Detect dataset input units and convert to the pretrained model's scale.

Wrappers convert raw S2 DN, Landsat C2 L2 counts, reflectance, or uint8 values to their
pretraining scale. SAR wrappers convert linear power to dB when required by their normalization
policy. They then apply model-specific per-band normalization.
"""

from collections.abc import Callable, Sequence
from enum import StrEnum

import torch

from geo_eval_harness.datasets.base import BandSpec
from geo_eval_harness.errors import UnsupportedNormalizationError

from ._band_mapping import ELEVATION_SENSORS, SAR_ORBIT_SENSORS

# ESA's L1C TCI saturates at 255 for DN 3558 (reflectance 0.3558):
# https://sentinel.esa.int/web/sentinel/user-guides/sentinel-2-msi/definitions
_S2_TCI_SATURATION_DN = 3558.0

# USGS Landsat Collection 2 Level-2 surface reflectance scale and additive offset:
# https://www.usgs.gov/landsat-missions/landsat-collection-2-level-2-science-products
_LANDSAT_C2_L2_SCALE = 0.0000275
_LANDSAT_C2_L2_OFFSET = -0.2

_NON_OPTICAL_SENSORS = SAR_ORBIT_SENSORS | ELEVATION_SENSORS
_NON_OPTICAL_UNITS = frozenset({"db", "linear_power"})


class InputUnit(StrEnum):
    """Input scales used by GeoBench image tensors."""

    S2_DN = "s2_dn"  # raw Sentinel-2 sensor counts, 0..~10000+
    LANDSAT_C2_L2_DN = "landsat_c2_l2_dn"  # USGS Landsat C2 L2 SR counts (DN * 2.75e-5 - 0.2)
    REFLECTANCE_0_1 = "reflectance_0_1"  # already-normalized, ~0..1 (2.8 max in m-so2sat)
    UINT8 = "uint8"  # 0..255 NAIP / Landsat L1
    S2_TCI = "s2_tci"  # 0..255 Sentinel-2 L1C true-color image; never detected from data


def detect_input_unit(bands: list[BandSpec]) -> InputUnit:
    """Infer one source unit from declared ``BandSpec.unit`` values and per-band ``max`` magnitudes.

    Per sensor group:

    * any band declaring ``unit == "landsat_c2_l2_dn"`` -> :attr:`LANDSAT_C2_L2_DN`
    * else any band with ``max > 1000`` -> :attr:`S2_DN`
    * else any band with ``max > 10`` -> :attr:`UINT8`
    * otherwise -> :attr:`REFLECTANCE_0_1`

    Raises ``ValueError`` when sensor groups disagree on the inferred unit.
    """
    by_sensor: dict[str, list[BandSpec]] = {}
    for band in bands:
        by_sensor.setdefault(band.sensor, []).append(band)

    units = {_detect_band_group_unit(sensor_bands) for sensor_bands in by_sensor.values()}
    if len(units) != 1:
        details = [
            (
                sensor,
                [(b.name, b.max) for b in sensor_bands],
                _detect_band_group_unit(sensor_bands).value,
            )
            for sensor, sensor_bands in by_sensor.items()
        ]
        raise ValueError(
            "Cannot infer one input unit for mixed-scale bands: "
            f"{details}. Select a single-scale band set or use bandspec_zscore/identity."
        )
    return units.pop()


def is_non_optical_band(band: BandSpec) -> bool:
    """Whether ``band`` represents non-optical data (SAR or elevation)."""
    return band.sensor.lower() in _NON_OPTICAL_SENSORS or band.unit in _NON_OPTICAL_UNITS


def _detect_band_group_unit(bands: list[BandSpec]) -> InputUnit:
    non_optical = [(b.sensor, b.name, b.unit) for b in bands if is_non_optical_band(b)]
    if non_optical:
        raise UnsupportedNormalizationError(
            "Cannot infer one input unit for non-optical bands "
            f"{non_optical}. Use --normalization dataset."
        )
    declared = {b.unit for b in bands if b.unit is not None}
    if InputUnit.LANDSAT_C2_L2_DN.value in declared:
        return InputUnit.LANDSAT_C2_L2_DN
    max_value = max(b.max for b in bands)
    if max_value > 1000:
        return InputUnit.S2_DN
    if max_value > 10:
        return InputUnit.UINT8
    return InputUnit.REFLECTANCE_0_1


def to_reflectance(images: torch.Tensor, src: InputUnit) -> torch.Tensor:
    """Bring values into roughly ``[0, 1]`` reflectance space."""
    if src == InputUnit.S2_DN:
        return images / 10000.0
    if src == InputUnit.LANDSAT_C2_L2_DN:
        return (images * _LANDSAT_C2_L2_SCALE + _LANDSAT_C2_L2_OFFSET).clamp(min=0.0)
    if src == InputUnit.UINT8:
        return images / 255.0
    return images


def to_s2_dn(images: torch.Tensor, src: InputUnit) -> torch.Tensor:
    """Bring values into S2 DN scale (~``[0, 10000]``)."""
    if src == InputUnit.S2_DN:
        return images
    if src == InputUnit.LANDSAT_C2_L2_DN:
        return to_reflectance(images, src) * 10000.0
    if src == InputUnit.REFLECTANCE_0_1:
        return images * 10000.0
    # UINT8 to DN: rescale [0, 255] -> [0, 10000].
    return images * (10000.0 / 255.0)


def to_uint8(images: torch.Tensor, src: InputUnit) -> torch.Tensor:
    """Bring values into uint8 scale (~``[0, 255]``).

    Returns values on the ``0..255`` scale without dividing by 255;
    callers expecting divided-by-255 inputs (such as
    ``build_model_native_normalizer`` for :attr:`InputUnit.UINT8`) use
    :func:`to_reflectance` instead.
    """
    if src == InputUnit.UINT8:
        return images
    if src == InputUnit.LANDSAT_C2_L2_DN:
        return to_reflectance(images, src) * 255.0
    if src == InputUnit.REFLECTANCE_0_1:
        return images * 255.0
    # S2 DN to uint8: rescale [0, 10000] -> [0, 255].
    return images * (255.0 / 10000.0)


def to_s2_tci(images: torch.Tensor, src: InputUnit) -> torch.Tensor:
    """Bring values into Sentinel-2 L1C TCI scale, clipped to ``[0, 255]``.

    Used for Satlas Sentinel-2 RGB backbones, which were trained on TCI divided by 255.
    uint8 inputs are already display-scaled RGB, so they pass through unchanged.
    """
    if src == InputUnit.UINT8:
        return images
    dn = to_s2_dn(images, src)
    return (dn * (255.0 / _S2_TCI_SATURATION_DN)).clamp(0.0, 255.0)


def to_rgb_display_scale(images: torch.Tensor, src: InputUnit) -> torch.Tensor:
    """Bring RGB values into the ``[0, 1]`` scale of 8-bit display imagery.

    Sentinel-2 DN, Landsat C2 L2 DN, and reflectance are stretched like ESA's TCI, where
    reflectance 0.3558 maps to 1, because plain reflectance (mean near 0.1) is much darker
    than the natural images that RGB-pretrained models saw. Other units use
    :func:`to_reflectance`.
    """
    if src in (InputUnit.S2_DN, InputUnit.LANDSAT_C2_L2_DN, InputUnit.REFLECTANCE_0_1):
        return to_s2_tci(images, src) / 255.0
    return to_reflectance(images, src)


def linear_power_to_db(images: torch.Tensor) -> torch.Tensor:
    """Convert SAR linear power to dB, flooring power at 1e-6 without mutating inputs."""
    return 10.0 * torch.log10(images.clamp(min=1e-6))


def sar_db_converter(
    bands: list[BandSpec], indices: Sequence[int]
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return a converter from the bands' declared SAR unit to dB for the selected channels."""
    undeclared = [bands[i].name for i in indices if bands[i].unit not in ("db", "linear_power")]
    if undeclared:
        raise UnsupportedNormalizationError(
            f"Model-native SAR normalization needs SAR bands in 'db' or 'linear_power'; "
            f"{undeclared} declare no unit. Use --normalization dataset."
        )
    log_channels = [i for i in indices if bands[i].unit == "linear_power"]

    if not log_channels:
        return lambda x: x

    def convert(x: torch.Tensor) -> torch.Tensor:
        x = x.clone()
        x[:, log_channels] = linear_power_to_db(x[:, log_channels])
        return x

    return convert


def convert_unit(images: torch.Tensor, src: InputUnit, dst: InputUnit) -> torch.Tensor:
    """Convert image values between input scales; leave them unchanged if src == dst."""
    if src == dst:
        return images
    if dst == InputUnit.S2_DN:
        return to_s2_dn(images, src)
    if dst == InputUnit.REFLECTANCE_0_1:
        return to_reflectance(images, src)
    if dst == InputUnit.UINT8:
        return to_uint8(images, src)
    if dst == InputUnit.S2_TCI:
        return to_s2_tci(images, src)
    raise ValueError(f"convert_unit: unknown target unit {dst}")
