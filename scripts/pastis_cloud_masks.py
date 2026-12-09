#!/usr/bin/env python3
"""Derive per-pixel PASTIS Sentinel-2 validity masks from the L2A scene classification (SCL).

For every PASTIS S2 acquisition date of a patch, find the Planetary Computer ``sentinel-2-l2a``
items of the patch's MGRS tile on that day, read the 20 m SCL window covering the 1,280 m footprint
(a north-up square in the tile's UTM CRS whose upper-left corner comes from the patch index),
resample it nearest to the 128 x 128 10 m grid, merge same-day items per pixel, and store
``valid = SCL not in {0, 1, 3, 8, 9}``. Dates without an item, or whose items hold no data over
the footprint, are stored all-invalid with a reason. The sidecar format is documented in
``geo_eval_harness.datasets.pastis_clouds``. Complete sidecars are skipped, so reruns resume.

Retrieval needs the optional ``pystac-client`` and ``planetary-computer`` packages; ``--dry-run``
lists the pending queries without them and without network access. ``--b04-out`` also stores the
10 m B04 window read through the same grid (``b04``, ``dates``, ``scl_item``) for checking
co-registration against the published PASTIS imagery with ``coregistration_correlation``.

Usage::

    $ python scripts/pastis_cloud_masks.py --out data/pastis_scl --dry-run
    $ python scripts/pastis_cloud_masks.py --index data/pastis_mpc/patches.csv \
        --out data/pastis_scl --patch-ids 10000 10001 --b04-out data/pastis_scl_b04
"""

import argparse
import csv
import json
import logging
import sys
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.windows import Window

from geo_eval_harness.datasets.pastis_clouds import (
    PATCH_SIZE,
    PatchSidecar,
    footprint_window,
    resample_window,
    save_npz_atomic,
    scl_to_valid,
    sidecar_matches,
    write_sidecar,
)

logger = logging.getLogger(__name__)

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTION = "sentinel-2-l2a"
NO_ITEM = "no_stac_item"
NO_SCL_ASSET = "no_scl_asset"
NO_DATA_IN_FOOTPRINT = "no_data_in_footprint"
SCL_NO_DATA = 0


@dataclass(frozen=True)
class Patch:
    """One PASTIS footprint from the patch index."""

    patch_id: int
    tile: str
    epsg: int
    west: float
    north: float


@dataclass(frozen=True)
class DateResult:
    """Outcome of one (patch, date) query: SCL and optional B04 on the patch grid, or a reason."""

    item_id: str
    scl: np.ndarray | None
    reason: str = ""
    b04: np.ndarray | None = None


Fetch = Callable[[Patch, int], DateResult]


def load_patches(index: Path, patch_ids: Sequence[int] | None = None) -> list[Patch]:
    """Read the patch index, optionally restricted to ``patch_ids`` (all must exist)."""
    with index.open(newline="") as stream:
        patches = {
            int(row["patch_id"]): Patch(
                patch_id=int(row["patch_id"]),
                tile=row["tile"],
                epsg=int(row["epsg"]),
                west=float(row["west"]),
                north=float(row["north"]),
            )
            for row in csv.DictReader(stream)
        }
    if patch_ids is None:
        return [patches[key] for key in sorted(patches)]
    unknown = sorted(set(patch_ids) - patches.keys())
    if unknown:
        raise ValueError(f"Patch ids not in {index}: {unknown}")
    return [patches[key] for key in patch_ids]


def load_s2_dates(metadata: Path) -> dict[int, list[int]]:
    """Return each patch's S2 ``YYYYMMDD`` dates in the PASTIS order from the official metadata."""
    features = json.loads(metadata.read_text())["features"]
    dates = {}
    for feature in features:
        properties = feature["properties"]
        by_index = properties["dates-S2"]
        dates[int(properties["ID_PATCH"])] = [
            int(by_index[key]) for key in sorted(by_index, key=int)
        ]
    return dates


def mgrs_tile(tile: str) -> str:
    """Convert a PASTIS tile name (``t30uxv``) to the STAC ``s2:mgrs_tile`` value (``30UXV``)."""
    if len(tile) != 6 or tile[0].lower() != "t":
        raise ValueError(f"Unexpected PASTIS tile name: {tile!r}")
    return tile[1:].upper()


def iso_date(date: int) -> str:
    """Format ``YYYYMMDD`` as ``YYYY-MM-DD``."""
    return f"{date // 10000:04d}-{date // 100 % 100:02d}-{date % 100:02d}"


def _b04_complete(path: Path, dates: list[int]) -> bool:
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as archive:
            return archive["dates"].tolist() == dates and archive["b04"].shape[0] == len(dates)
    except (
        KeyError,
        ValueError,
        zipfile.BadZipFile,
        EOFError,
    ):  # allow-except: malformed files are recomputed
        return False


def _outputs_complete(patch: Patch, dates: list[int], out: Path, b04_out: Path | None) -> bool:
    name = f"{patch.patch_id}.npz"
    if not sidecar_matches(out / name, dates):
        return False
    return b04_out is None or _b04_complete(b04_out / name, dates)


def pending_patches(
    patches: Sequence[Patch], dates_by_patch: dict[int, list[int]], out: Path, b04_out: Path | None
) -> list[Patch]:
    """Return the patches whose outputs are missing, malformed, or stored for other dates."""
    missing = [patch.patch_id for patch in patches if patch.patch_id not in dates_by_patch]
    if missing:
        raise ValueError(f"No S2 dates in the metadata for patches {missing}")
    return [
        patch
        for patch in patches
        if not _outputs_complete(patch, dates_by_patch[patch.patch_id], out, b04_out)
    ]


def read_footprint(href: str, patch: Patch) -> np.ndarray:
    """Read the raster window covering ``patch`` and resample it nearest to the 10 m patch grid.

    Raises:
        ValueError: If the raster is not north-up with square pixels in the patch's CRS, or
            does not cover the footprint.
    """
    with rasterio.open(href) as source:
        transform = source.transform
        if source.crs is None or source.crs.to_epsg() != patch.epsg:
            raise ValueError(f"{href}: CRS {source.crs} is not EPSG:{patch.epsg}")
        if transform.b or transform.d or transform.a != -transform.e:
            raise ValueError(f"{href}: expected north-up square pixels, got {transform}")
        window = footprint_window(
            patch.west, patch.north, origin=(transform.c, transform.f), resolution=transform.a
        )
        if (
            min(window.row_off, window.col_off) < 0
            or window.row_off + window.height > source.height
            or window.col_off + window.width > source.width
        ):
            raise ValueError(f"{href}: patch {patch.patch_id} footprint leaves the raster")
        data = source.read(
            1, window=Window(window.col_off, window.row_off, window.width, window.height)
        )
    return resample_window(data, window)


def combine_items(
    items: Sequence[Any],
    patch: Patch,
    *,
    with_b04: bool,
    read: Callable[[str, Patch], np.ndarray] = read_footprint,
) -> DateResult:
    """Merge the footprint windows of all same-day items of a tile into one result.

    Same-day items of one tile can each cover only part of it (datastrip boundaries) or be
    reprocessed copies. Candidates are ordered by descending id (latest processing first), and each
    pixel takes the first candidate whose SCL there is not no-data; B04 follows the same choice.

    Args:
        items: STAC items of the patch's tile on one day.
        patch: Footprint to read.
        with_b04: Whether to also read B04.
        read: Window reader, ``read_footprint`` by default.

    Returns:
        The merged result; ``item_id`` lists the candidates with an SCL asset, comma-separated.
    """
    candidates = sorted(
        (item for item in items if "SCL" in item.assets), key=lambda item: item.id, reverse=True
    )
    if not candidates:
        return DateResult(item_id="", scl=None, reason=NO_SCL_ASSET if items else NO_ITEM)
    if len(candidates) > 1:
        logger.info("%d same-day items for patch %d", len(candidates), patch.patch_id)
    scl = b04 = None
    for item in candidates:
        item_scl = read(item.assets["SCL"].href, patch)
        if scl is None:
            scl = item_scl.copy()
            fill = np.ones(scl.shape, dtype=bool)
        else:
            fill = (scl == SCL_NO_DATA) & (item_scl != SCL_NO_DATA)
            scl[fill] = item_scl[fill]
        if with_b04:
            item_b04 = read(item.assets["B04"].href, patch)
            b04 = item_b04.copy() if b04 is None else np.where(fill, item_b04, b04)
        if not (scl == SCL_NO_DATA).any():
            break
    item_id = ",".join(item.id for item in candidates)
    reason = NO_DATA_IN_FOOTPRINT if (scl == SCL_NO_DATA).all() else ""
    return DateResult(item_id=item_id, scl=scl, reason=reason, b04=b04)


def build_sidecars(
    patch: Patch, dates: list[int], fetch: Fetch
) -> tuple[PatchSidecar, np.ndarray | None]:
    """Query every date of ``patch``; return its sidecar and optional ``(T, H, W)`` B04 stack."""
    shape = (PATCH_SIZE, PATCH_SIZE)
    valid = np.zeros((len(dates), *shape), dtype=bool)
    b04 = None
    items, reasons = [], []
    for index, date in enumerate(dates):
        result = fetch(patch, date)
        if result.scl is not None:
            valid[index] = scl_to_valid(result.scl)
        if result.b04 is not None:
            if b04 is None:
                b04 = np.zeros((len(dates), *shape), dtype=result.b04.dtype)
            b04[index] = result.b04
        items.append(result.item_id)
        reasons.append(result.reason)
    sidecar = PatchSidecar(
        valid=valid,
        dates=np.asarray(dates, dtype=np.int64),
        scl_item=np.asarray(items, dtype=str),
        reason=np.asarray(reasons, dtype=str),
    )
    return sidecar, b04


def _write_b04(path: Path, sidecar: PatchSidecar, b04: np.ndarray | None) -> None:
    """Store the B04 stack with the sidecar's dates and items; dates without an item hold zeros."""
    if b04 is None:
        b04 = np.zeros(sidecar.valid.shape, dtype=np.uint16)
    save_npz_atomic(path, b04=b04, dates=sidecar.dates, scl_item=sidecar.scl_item)


def run(
    patches: Sequence[Patch],
    dates_by_patch: dict[int, list[int]],
    out: Path,
    fetch: Fetch,
    b04_out: Path | None = None,
) -> int:
    """Write sidecars for every pending patch; return how many patches were processed."""
    pending = pending_patches(patches, dates_by_patch, out, b04_out)
    logger.info("%d of %d patches pending", len(pending), len(patches))
    for patch in pending:
        sidecar, b04 = build_sidecars(patch, dates_by_patch[patch.patch_id], fetch)
        if b04_out is not None:
            _write_b04(b04_out / f"{patch.patch_id}.npz", sidecar, b04)
        write_sidecar(out / f"{patch.patch_id}.npz", sidecar)
        logger.info(
            "Patch %d: %d dates, %d without data, %.1f%% clear pixels",
            patch.patch_id,
            len(sidecar.dates),
            int((sidecar.reason != "").sum()),
            100 * float(sidecar.valid.mean()),
        )
    return len(pending)


def plan_lines(patches: Sequence[Patch], dates_by_patch: dict[int, list[int]]) -> list[str]:
    """Return one tab-separated ``patch_id, date, tile`` line per planned STAC query."""
    return [
        f"{patch.patch_id}\t{iso_date(date)}\t{mgrs_tile(patch.tile)}"
        for patch in patches
        for date in dates_by_patch[patch.patch_id]
    ]


def make_planetary_computer_fetch(*, with_b04: bool) -> Fetch:
    """Return a fetch function that queries Planetary Computer and reads signed COG windows."""
    import planetary_computer
    import pystac_client

    catalog = pystac_client.Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)

    def fetch(patch: Patch, date: int) -> DateResult:
        search = catalog.search(
            collections=[COLLECTION],
            datetime=iso_date(date),
            query={"s2:mgrs_tile": {"eq": mgrs_tile(patch.tile)}},
        )
        return combine_items(list(search.items()), patch, with_b04=with_b04)

    return fetch


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--index", type=Path, default=Path("data/pastis_mpc/patches.csv"))
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("data/pastis_mpc/metadata.geojson"),
        help="Official PASTIS metadata with dates-S2.",
    )
    parser.add_argument("--out", type=Path, default=Path("data/pastis_scl"))
    parser.add_argument("--patch-ids", nargs="+", type=int, default=None)
    parser.add_argument("--b04-out", type=Path, default=None, help="Also store B04 windows here.")
    parser.add_argument(
        "--dry-run", action="store_true", help="List pending (patch, date, tile) queries and exit."
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Run the command-line interface."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    patches = load_patches(args.index, args.patch_ids)
    dates_by_patch = load_s2_dates(args.metadata)
    if args.dry_run:
        pending = pending_patches(patches, dates_by_patch, args.out, args.b04_out)
        lines = plan_lines(pending, dates_by_patch)
        sys.stdout.write("".join(f"{line}\n" for line in lines))
        logger.info("%d queries for %d pending patches", len(lines), len(pending))
        return
    run(
        patches,
        dates_by_patch,
        args.out,
        make_planetary_computer_fetch(with_b04=args.b04_out is not None),
        args.b04_out,
    )


if __name__ == "__main__":
    main()
