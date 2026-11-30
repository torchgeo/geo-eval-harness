"""Map dataset BandSpec lists onto pretrained-model band slots."""

import logging
from dataclasses import dataclass, replace

import torch

from geo_eval_harness.bands import BandCompatibilityError, BandSpec

logger = logging.getLogger(__name__)


_RGB_ALIASES = {
    "red": "red",
    "r": "red",
    "b04": "red",
    "04": "red",
    "green": "green",
    "g": "green",
    "b03": "green",
    "03": "green",
    "blue": "blue",
    "b": "blue",
    "b02": "blue",
    "02": "blue",
}

_NIR_ALIASES = {
    "nir": "nir",
    "b08": "nir",
    "08": "nir",
    "nir_narrow": "nir_narrow",
    "red_edge_4": "nir_narrow",
    "rededge4": "nir_narrow",
    "b8a": "nir_narrow",
    "8a": "nir_narrow",
}

_SWIR_ALIASES = {
    "swir1": "swir1",
    "swir_1": "swir1",
    "b11": "swir1",
    "11": "swir1",
    "swir2": "swir2",
    "swir_2": "swir2",
    "b12": "swir2",
    "12": "swir2",
}

_S2_EXTRA = {
    "b01": "coastal",
    "01": "coastal",
    "coastal": "coastal",
    "coastal_aerosol": "coastal",
    "b05": "rededge1",
    "05": "rededge1",
    "rededge1": "rededge1",
    "red_edge_1": "rededge1",
    "b06": "rededge2",
    "06": "rededge2",
    "rededge2": "rededge2",
    "red_edge_2": "rededge2",
    "b07": "rededge3",
    "07": "rededge3",
    "rededge3": "rededge3",
    "red_edge_3": "rededge3",
    "b09": "watervapor",
    "09": "watervapor",
    "watervapor": "watervapor",
    "water_vapour": "watervapor",
    "water_vapor": "watervapor",
    "b10": "cirrus",
    "10": "cirrus",
    "cirrus": "cirrus",
    "swir_cirrus": "cirrus",
}

_SAR = {"vv": "vv", "vh": "vh", "hh": "hh", "hv": "hv"}

_BAND_ALIASES: dict[str, str] = {
    **_RGB_ALIASES,
    **_NIR_ALIASES,
    **_SWIR_ALIASES,
    **_S2_EXTRA,
    **_SAR,
}


#: Sentinel-2A MSI center wavelengths in micrometers, from ESA's spectral response data.
#: Used when a band has no wavelength_um; values for other sensors are approximate.
S2_WAVELENGTHS_UM: dict[str, float] = {
    "coastal": 0.443,
    "blue": 0.490,
    "green": 0.560,
    "red": 0.665,
    "rededge1": 0.705,
    "rededge2": 0.740,
    "rededge3": 0.783,
    "nir": 0.842,
    "nir_narrow": 0.865,
    "watervapor": 0.945,
    "cirrus": 1.375,
    "swir1": 1.610,
    "swir2": 2.190,
}

#: The 12 Sentinel-2 L2A bands in MSI order, by canonical name: L1C without cirrus (B10).
S2_L2A_BANDS: tuple[str, ...] = (
    "coastal",
    "blue",
    "green",
    "red",
    "rededge1",
    "rededge2",
    "rededge3",
    "nir",
    "nir_narrow",
    "watervapor",
    "swir1",
    "swir2",
)

#: ``BandSpec.sensor`` tags of SAR bands that carry no orbit direction.
SAR_SENSORS: frozenset[str] = frozenset({"s1", "sar"})

#: :data:`SAR_SENSORS` plus the per-orbit Sentinel-1 tags.
SAR_ORBIT_SENSORS: frozenset[str] = SAR_SENSORS | {"s1_asc", "s1_desc"}

#: ``BandSpec.sensor`` tags of elevation channels, which datasets also use as the band name.
ELEVATION_SENSORS: frozenset[str] = frozenset({"dem", "elevation"})

#: Substitute blue (0.49 um) for missing coastal aerosol (0.443 um), its nearest spectral neighbor.
#: Callers can override or disable this approximation with ``band_fallbacks``.
DEFAULT_BAND_FALLBACKS: dict[str, str] = {"coastal": "blue"}


def canonical_band_name(name: str) -> str:
    """Map an input band name to the canonical short name."""
    key = name.strip().lower().replace(" ", "")
    head = key.split("-")[0]
    if head in _BAND_ALIASES:
        return _BAND_ALIASES[head]
    return _BAND_ALIASES.get(key, key)


def sar_polarization(band: BandSpec) -> str:
    """Return a SAR band's canonical name without an orbit suffix (``vv_asc`` gives ``vv``)."""
    return canonical_band_name(band.name).removesuffix("_asc").removesuffix("_desc")


def band_wavelength_um(band: BandSpec) -> float | None:
    """Return a band's center wavelength, or the Sentinel-2 one for its canonical name.

    ``None`` when the band declares no wavelength and has no Sentinel-2 namesake.
    """
    if band.wavelength_um is not None:
        return band.wavelength_um
    return S2_WAVELENGTHS_UM.get(canonical_band_name(band.name))


def is_ordered_rgb(bands: list[BandSpec]) -> bool:
    """Whether ``bands`` are exactly red, green, and blue, in that order."""
    return [canonical_band_name(b.name) for b in bands] == ["red", "green", "blue"]


def hls_band_specs(bands: list[BandSpec]) -> list[BandSpec]:
    """Name Landsat's NIR band ``nir_narrow``, the band it shares with Sentinel-2 B8A in HLS.

    Landsat OLI B5 is centered at 0.865 um, like B8A; ``nir`` otherwise means the broad B08.
    """
    return [
        replace(b, name="nir_narrow")
        if b.sensor == "landsat" and canonical_band_name(b.name) == "nir"
        else b
        for b in bands
    ]


def resolve_src_indices(
    src_bands: list[BandSpec],
    *,
    preferred_sensors: tuple[str, ...] = (),
) -> dict[str, int]:
    """Map each canonical band name to one source channel index.

    When two source bands share a canonical name, the sensor listed earliest
    in ``preferred_sensors`` wins; ties keep the first occurrence.
    """
    best: dict[str, tuple[int, int]] = {}
    for i, b in enumerate(src_bands):
        name = canonical_band_name(b.name)
        rank = (
            preferred_sensors.index(b.sensor)
            if b.sensor in preferred_sensors
            else len(preferred_sensors)
        )
        if name not in best or rank < best[name][0]:
            best[name] = (rank, i)
    return {name: i for name, (_, i) in best.items()}


def select_src_bands(
    src_bands: list[BandSpec],
    target_band_names: list[str],
    *,
    preferred_sensors: tuple[str, ...] = (),
) -> tuple[list[int], list[str]]:
    """Select source channel indices for the targets present in ``src_bands``.

    Missing targets are dropped rather than zero-filled.  Returns
    ``(indices, selected)`` in target order.
    """
    src_index = resolve_src_indices(src_bands, preferred_sensors=preferred_sensors)
    indices: list[int] = []
    selected: list[str] = []
    for name in target_band_names:
        idx = src_index.get(canonical_band_name(name))
        if idx is not None:
            indices.append(idx)
            selected.append(name)
    if not indices:
        available = sorted(src_index)
        raise BandCompatibilityError(
            f"select_src_bands: none of the target bands {target_band_names} are present. "
            f"Available canonical bands: {available}."
        )
    return indices, selected


@dataclass(frozen=True, kw_only=True)
class BandMappingPolicy:
    """Choose source sensors and how to handle missing model bands."""

    allow_missing: bool = False
    preferred_sensors: tuple[str, ...] = ()
    band_fallbacks: dict[str, str] | None = None


def map_to_model_bands(
    images: torch.Tensor,
    src_bands: list[BandSpec],
    target_band_names: list[str],
    *,
    policy: BandMappingPolicy = BandMappingPolicy(),
) -> tuple[torch.Tensor, list[bool]]:
    """Rearrange ``images`` from src band order to ``target_band_names``, zero-filling gaps.

    Missing bands use ``policy.band_fallbacks`` (default :data:`DEFAULT_BAND_FALLBACKS`).
    Each fallback copies a spectral neighbor.
    Remaining gaps raise unless ``policy.allow_missing=True`` enables zero-filling.
    Set ``policy.band_fallbacks={}`` to disable substitution.

    Returns ``(mapped, missing)``; ``missing[i]`` is True only for zero-filled slots.
    """
    if images.shape[1] != len(src_bands):
        raise ValueError(
            f"map_to_model_bands: images has {images.shape[1]} channels but "
            f"src_bands has {len(src_bands)} entries."
        )
    src_index = resolve_src_indices(src_bands, preferred_sensors=policy.preferred_sensors)
    fallbacks = DEFAULT_BAND_FALLBACKS if policy.band_fallbacks is None else policy.band_fallbacks

    B, _, H, W = images.shape
    out = torch.zeros(B, len(target_band_names), H, W, device=images.device, dtype=images.dtype)
    missing: list[bool] = []
    for j, name in enumerate(target_band_names):
        canon = canonical_band_name(name)
        idx = src_index.get(canon)
        if idx is None and canon in fallbacks:
            fallback_idx = src_index.get(canonical_band_name(fallbacks[canon]))
            if fallback_idx is not None:
                logger.warning(
                    "map_to_model_bands: %r missing from source bands; substituting %r "
                    "(spectrally nearest available band) instead of zero-fill.",
                    name,
                    fallbacks[canon],
                )
                idx = fallback_idx
        if idx is None:
            if not policy.allow_missing:
                available = [canonical_band_name(b.name) for b in src_bands]
                raise BandCompatibilityError(
                    f"Missing required model band {name!r}. Available canonical bands: "
                    f"{available}. Set policy.allow_missing=True only for an explicit zero-fill ablation."
                )
            missing.append(True)
            continue
        out[:, j] = images[:, idx]
        missing.append(False)
    return out, missing
