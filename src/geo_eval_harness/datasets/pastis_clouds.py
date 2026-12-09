"""Per-pixel PASTIS Sentinel-2 validity masks derived from the L2A scene classification (SCL).

``scripts/pastis_cloud_masks.py`` writes one sidecar ``<root>/<patch_id>.npz`` per patch:

- ``valid``: ``(T, 128, 128)`` bool, ``True`` for clear pixels.
- ``dates``: ``(T,)`` int ``YYYYMMDD``, in the PASTIS S2 date order.
- ``scl_item``: ``(T,)`` str comma-separated STAC item ids merged for the date, empty when none.
- ``reason``: ``(T,)`` str, empty when the items hold data over the footprint, otherwise why the
  date is all-invalid.
"""

import math
import os
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

# No data, saturated/defective, cloud shadow, cloud medium and high probability. Thin cirrus (10)
# and snow (11) stay valid.
INVALID_SCL_CLASSES = (0, 1, 3, 8, 9)
MAX_SCL_CLASS = 11
PATCH_SIZE = 128
PIXEL_SIZE = 10.0
SIDECAR_KEYS = ("valid", "dates", "scl_item", "reason")


@dataclass(frozen=True)
class RasterWindow:
    """Raster window covering a patch footprint and the nearest source pixel of each patch pixel.

    Attributes:
        row_off: First raster row of the window.
        col_off: First raster column of the window.
        height: Window height in raster pixels.
        width: Window width in raster pixels.
        rows: ``(size,)`` window-relative row of each patch row.
        cols: ``(size,)`` window-relative column of each patch column.
    """

    row_off: int
    col_off: int
    height: int
    width: int
    rows: np.ndarray
    cols: np.ndarray


@dataclass(frozen=True)
class PatchSidecar:
    """In-memory content of one sidecar; see the module docstring for the field layout."""

    valid: np.ndarray
    dates: np.ndarray
    scl_item: np.ndarray
    reason: np.ndarray

    def __post_init__(self) -> None:
        """Reject arrays whose shapes or dtypes disagree with the sidecar format."""
        if self.valid.ndim != 3 or self.valid.dtype != np.bool_:
            raise ValueError(f"valid must be a (T, H, W) bool array, got {self.valid.shape}")
        steps = self.valid.shape[0]
        if self.dates.shape != (steps,) or not np.issubdtype(self.dates.dtype, np.integer):
            raise ValueError(f"dates must be a ({steps},) integer array")
        for name in ("scl_item", "reason"):
            value = getattr(self, name)
            if value.shape != (steps,) or value.dtype.kind != "U":
                raise ValueError(f"{name} must be a ({steps},) str array")


def scl_to_valid(scl: np.ndarray) -> np.ndarray:
    """Return a bool mask that is ``True`` where an SCL class counts as a clear observation.

    Raises:
        ValueError: If ``scl`` holds values outside the SCL classes 0-11.
    """
    if scl.size and (scl.min() < 0 or scl.max() > MAX_SCL_CLASS):
        raise ValueError(f"SCL values must lie in 0..{MAX_SCL_CLASS}")
    return ~np.isin(scl, INVALID_SCL_CLASSES)


def footprint_window(
    west: float,
    north: float,
    *,
    origin: tuple[float, float],
    resolution: float,
    size: int = PATCH_SIZE,
) -> RasterWindow:
    """Locate a north-up ``size`` x ``size`` 10 m patch in a north-up raster of any resolution.

    The patch corner is snapped to the nearest 10 m pixel edge of the tile grid, which shares
    the raster ``origin``; each patch pixel then takes the raster pixel containing its center
    (nearest-neighbor resampling).

    Args:
        west: Easting of the patch's upper-left corner in the raster CRS.
        north: Northing of the patch's upper-left corner in the raster CRS.
        origin: ``(x, y)`` upper-left corner of the raster.
        resolution: Raster pixel size in CRS units.
        size: Patch side in 10 m pixels.

    Returns:
        The covering raster window and per-axis window-relative source indices.
    """
    origin_x, origin_y = origin
    first_col = round((west - origin_x) / PIXEL_SIZE)
    first_row = round((origin_y - north) / PIXEL_SIZE)
    centers = np.arange(size) + 0.5
    cols = np.floor((first_col + centers) * PIXEL_SIZE / resolution).astype(np.int64)
    rows = np.floor((first_row + centers) * PIXEL_SIZE / resolution).astype(np.int64)
    return RasterWindow(
        row_off=int(rows[0]),
        col_off=int(cols[0]),
        height=int(rows[-1] - rows[0] + 1),
        width=int(cols[-1] - cols[0] + 1),
        rows=rows - rows[0],
        cols=cols - cols[0],
    )


def resample_window(data: np.ndarray, window: RasterWindow) -> np.ndarray:
    """Return the ``(size, size)`` patch sampled from the raster pixels read for ``window``.

    Raises:
        ValueError: If ``data`` does not have the window's shape.
    """
    if data.shape != (window.height, window.width):
        raise ValueError(f"Expected a {(window.height, window.width)} window, got {data.shape}")
    return data[np.ix_(window.rows, window.cols)]


def save_npz_atomic(path: Path, **arrays: np.ndarray) -> None:
    """Write a compressed ``.npz`` atomically so an interrupted run never leaves a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **cast("dict[str, Any]", arrays))
    os.replace(temporary, path)


def write_sidecar(path: Path, sidecar: PatchSidecar) -> None:
    """Write ``sidecar`` to ``path`` atomically."""
    save_npz_atomic(path, **{key: getattr(sidecar, key) for key in SIDECAR_KEYS})


def read_sidecar(path: Path) -> PatchSidecar:
    """Load and validate one sidecar.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the file is not a well-formed sidecar.
    """
    if not path.is_file():
        raise FileNotFoundError(f"PASTIS cloud-mask sidecar not found: {path}")
    try:
        with np.load(path, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in SIDECAR_KEYS}
    except (
        KeyError,
        zipfile.BadZipFile,
        EOFError,
    ) as error:  # allow-except: report a malformed sidecar uniformly
        raise ValueError(f"Malformed PASTIS cloud-mask sidecar {path}: {error}") from error
    return PatchSidecar(**arrays)


def sidecar_matches(path: Path, dates: Sequence[int]) -> bool:
    """Return whether ``path`` is a readable sidecar for exactly ``dates``, in order."""
    try:
        sidecar = read_sidecar(path)
    except (
        FileNotFoundError,
        ValueError,
    ):  # allow-except: absent or malformed files are recomputed
        return False
    return sidecar.dates.tolist() == list(dates)


def load_pixel_valid(root: Path, patch_id: int, dates: Sequence[int]) -> torch.Tensor:
    """Return the ``(T, H, W)`` bool clear-pixel mask of ``patch_id`` for the requested dates.

    Args:
        root: Sidecar directory, for example ``data/pastis_scl``.
        patch_id: PASTIS patch id.
        dates: Requested ``YYYYMMDD`` acquisition dates in the order of the returned frames;
            any subset of the stored dates.

    Returns:
        Bool tensor whose frame ``t`` is the mask of ``dates[t]``.

    Raises:
        FileNotFoundError: If the patch has no sidecar.
        ValueError: If a requested date is absent from the sidecar or the sidecar repeats a date.
    """
    path = Path(root) / f"{patch_id}.npz"
    sidecar = read_sidecar(path)
    stored = sidecar.dates.tolist()
    if len(set(stored)) != len(stored):
        raise ValueError(f"{path} repeats acquisition dates")
    position = {date: index for index, date in enumerate(stored)}
    missing = [int(date) for date in dates if int(date) not in position]
    if missing:
        raise ValueError(f"{path} has no mask for requested dates {missing}")
    indices = [position[int(date)] for date in dates]
    return torch.from_numpy(sidecar.valid[indices].copy())


def coregistration_correlation(
    reference: np.ndarray, candidate: np.ndarray, valid: np.ndarray | None = None
) -> float:
    """Return the Pearson correlation of two co-located single-band images on common valid pixels.

    Use it to check that a band read through the patch grid (for example Planetary Computer B04)
    lines up with the published PASTIS band; a one-pixel shift visibly lowers the correlation on
    field-structured scenes.

    Args:
        reference: ``(H, W)`` published band.
        candidate: ``(H, W)`` band read through the same grid as the SCL masks.
        valid: Optional ``(H, W)`` bool mask of pixels to compare; non-finite pixels are
            always excluded.

    Returns:
        Pearson correlation coefficient.

    Raises:
        ValueError: If shapes differ, fewer than two pixels are valid, or either image is
            constant on them.
    """
    if reference.shape != candidate.shape or reference.ndim != 2:
        raise ValueError(
            f"Expected two equal (H, W) arrays, got {reference.shape}, {candidate.shape}"
        )
    common = np.isfinite(reference) & np.isfinite(candidate)
    if valid is not None:
        if valid.shape != reference.shape:
            raise ValueError(f"valid must have shape {reference.shape}, got {valid.shape}")
        common &= valid.astype(bool)
    x = reference[common].astype(np.float64)
    y = candidate[common].astype(np.float64)
    if x.size < 2:
        raise ValueError("Need at least two common valid pixels")
    x -= x.mean()
    y -= y.mean()
    scale = math.sqrt(float((x * x).sum() * (y * y).sum()))
    if scale == 0:
        raise ValueError("Correlation is undefined for a constant image")
    return float((x * y).sum() / scale)
