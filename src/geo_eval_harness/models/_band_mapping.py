"""Map dataset BandSpec lists onto pretrained-model band slots."""

import logging
from dataclasses import dataclass, replace

import torch

from geo_eval_harness.bands import BandCompatibilityError, BandSpec

logger = logging.getLogger(__name__)


#: Other accepted spellings of each canonical band name.
_BAND_SPELLINGS: dict[str, tuple[str, ...]] = {
    "red": ("r", "b04", "04"),
    "green": ("g", "b03", "03"),
    "blue": ("b", "b02", "02"),
    "nir": ("b08", "08"),
    "nir_narrow": ("red_edge_4", "rededge4", "b8a", "8a"),
    "swir1": ("swir_1", "b11", "11"),
    "swir2": ("swir_2", "b12", "12"),
    "coastal": ("b01", "01", "coastal_aerosol"),
    "rededge1": ("b05", "05", "red_edge_1"),
    "rededge2": ("b06", "06", "red_edge_2"),
    "rededge3": ("b07", "07", "red_edge_3"),
    "watervapor": ("b09", "09", "water_vapour", "water_vapor"),
    "cirrus": ("b10", "10", "swir_cirrus"),
    "vv": (),
    "vh": (),
    "hh": (),
    "hv": (),
}
_BAND_ALIASES: dict[str, str] = {
    spelling: name for name, others in _BAND_SPELLINGS.items() for spelling in (name, *others)
}

# Wavelength windows (micrometers) identify RGB despite names such as "red" and "b04".
_BLUE_UM = (0.45, 0.515)
_GREEN_UM = (0.515, 0.60)
_RED_UM = (0.60, 0.70)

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

#: ``BandSpec.sensor`` tags of every SAR or elevation band.
NON_OPTICAL_SENSORS: frozenset[str] = SAR_ORBIT_SENSORS | ELEVATION_SENSORS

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


def _rgb_indices(bands: list[BandSpec], candidates: list[int]) -> list[int] | None:
    """Return the red, green, and blue indices among ``candidates`` if each window has one band."""
    windows = (_RED_UM, _GREEN_UM, _BLUE_UM)
    matches: list[list[int]] = [[], [], []]
    for i in candidates:
        wavelength = bands[i].wavelength_um
        if wavelength is None:
            continue
        for found, (lo, hi) in zip(matches, windows, strict=True):
            if lo <= wavelength < hi:
                found.append(i)
    if any(len(found) != 1 for found in matches):
        return None
    return [found[0] for found in matches]


def rgb_first_permutation(bands: list[BandSpec]) -> list[int] | None:
    """Return a channel permutation with red/green/blue moved to the front.

    The triplet must be the only band in each red/green/blue wavelength window. When several
    sensors each carry one, such as Planet and Sentinel-2 in DynamicEarthNet, the first sensor in
    band order supplies it. ``None`` if no single triplet exists -- e.g. a SAR-only band set, or
    WorldView-3 whose yellow band shares the red window.
    """
    sensors = dict.fromkeys(band.sensor for band in bands)
    groups = [
        list(range(len(bands))),
        *([i for i, band in enumerate(bands) if band.sensor == sensor] for sensor in sensors),
    ]
    for group in groups:
        rgb_idx = _rgb_indices(bands, group)
        if rgb_idx is not None:
            return rgb_idx + [i for i in range(len(bands)) if i not in rgb_idx]
    return None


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
