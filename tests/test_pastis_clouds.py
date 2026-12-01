"""Tests for PASTIS SCL cloud-mask derivation, sidecars, and the pixel-validity reader."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from rasterio.io import MemoryFile
from rasterio.transform import from_origin

from geo_eval_harness.datasets.pastis_clouds import (
    PatchSidecar,
    coregistration_correlation,
    footprint_window,
    load_pixel_valid,
    read_sidecar,
    resample_window,
    scl_to_valid,
    write_sidecar,
)
from scripts import pastis_cloud_masks as masks

ORIGIN = (600000.0, 5500020.0)
EPSG = 32630


def _sidecar(dates: list[int]) -> PatchSidecar:
    valid = np.zeros((len(dates), 4, 4), dtype=bool)
    for index in range(len(dates)):
        valid[index, :, : index + 1] = True
    return PatchSidecar(
        valid=valid,
        dates=np.asarray(dates, dtype=np.int64),
        scl_item=np.asarray([f"item{d}" for d in dates], dtype=str),
        reason=np.asarray([""] * len(dates), dtype=str),
    )


def test_scl_classes_map_to_validity() -> None:
    valid = scl_to_valid(np.arange(12, dtype=np.uint8))
    # 0 no data, 1 defective, 3 shadow, 8/9 cloud are invalid; cirrus (10) and snow (11) are valid.
    expected = [False, False, True, False, True, True, True, True, False, False, True, True]
    assert valid.tolist() == expected
    with pytest.raises(ValueError, match="SCL values"):
        scl_to_valid(np.array([12]))


@pytest.mark.parametrize(("first_col", "first_row"), [(30, 50), (31, 49)])
def test_footprint_window_samples_nearest_20m_pixel(first_col: int, first_row: int) -> None:
    # Sub-meter corner offsets, as in the PASTIS index, snap to the tile's 10 m grid.
    west = ORIGIN[0] + first_col * 10 + 2.4
    north = ORIGIN[1] - first_row * 10 + 0.6
    window = footprint_window(west, north, origin=ORIGIN, resolution=20.0)
    assert (window.col_off, window.row_off) == (first_col // 2, first_row // 2)
    assert window.width == (first_col + 127) // 2 - first_col // 2 + 1
    raster = np.arange(200 * 200).reshape(200, 200)
    data = raster[
        window.row_off : window.row_off + window.height,
        window.col_off : window.col_off + window.width,
    ]
    patch = resample_window(data, window)
    rows = (first_row + np.arange(128)) // 2
    cols = (first_col + np.arange(128)) // 2
    np.testing.assert_array_equal(patch, raster[np.ix_(rows, cols)])
    with pytest.raises(ValueError, match="window"):
        resample_window(data[:-1], window)


def _geotiff(memfile: MemoryFile, data: np.ndarray, resolution: float, epsg: int = EPSG) -> str:
    with memfile.open(
        driver="GTiff",
        height=data.shape[0],
        width=data.shape[1],
        count=1,
        dtype=data.dtype,
        crs=f"EPSG:{epsg}",
        transform=from_origin(*ORIGIN, resolution, resolution),
    ) as dataset:
        dataset.write(data, 1)
    return memfile.name


@pytest.mark.parametrize("resolution", [20.0, 10.0])
def test_read_footprint_reads_window_from_georeferenced_raster(resolution: float) -> None:
    data = np.random.default_rng(0).integers(0, 12, (300, 300), dtype=np.uint8)
    patch = masks.Patch(1, "t30uxv", EPSG, west=ORIGIN[0] + 330.0, north=ORIGIN[1] - 490.0)
    scale = int(resolution // 10)
    with MemoryFile() as memfile:
        result = masks.read_footprint(_geotiff(memfile, data, resolution), patch)
    rows = (49 + np.arange(128)) // scale
    cols = (33 + np.arange(128)) // scale
    np.testing.assert_array_equal(result, data[np.ix_(rows, cols)])


@pytest.mark.parametrize(
    ("patch", "match"),
    [
        (masks.Patch(1, "t31tfj", 32631, ORIGIN[0], ORIGIN[1]), "CRS"),
        (masks.Patch(1, "t30uxv", EPSG, ORIGIN[0] + 2000.0, ORIGIN[1]), "leaves the raster"),
    ],
)
def test_read_footprint_rejects_wrong_crs_or_uncovered_footprint(
    patch: masks.Patch, match: str
) -> None:
    with MemoryFile() as memfile:
        href = _geotiff(memfile, np.zeros((100, 100), dtype=np.uint8), 20.0)
        with pytest.raises(ValueError, match=match):
            masks.read_footprint(href, patch)


def test_sidecar_round_trip_and_reader_alignment(tmp_path) -> None:
    sidecar = _sidecar([20190101, 20190111, 20190121])
    write_sidecar(tmp_path / "7.npz", sidecar)
    loaded = read_sidecar(tmp_path / "7.npz")
    for key in ("valid", "dates", "scl_item", "reason"):
        np.testing.assert_array_equal(getattr(loaded, key), getattr(sidecar, key))
    assert not list(tmp_path.glob("*.tmp"))

    pixel_valid = load_pixel_valid(tmp_path, 7, [20190121, 20190101])
    assert pixel_valid.dtype == torch.bool
    assert torch.equal(pixel_valid, torch.from_numpy(sidecar.valid[[2, 0]]))
    with pytest.raises(ValueError, match="20190105"):
        load_pixel_valid(tmp_path, 7, [20190101, 20190105])
    with pytest.raises(FileNotFoundError):
        load_pixel_valid(tmp_path, 8, [20190101])


def _fake_fetch(calls: list[tuple[int, int]]) -> masks.Fetch:
    def fetch(patch: masks.Patch, date: int) -> masks.DateResult:
        calls.append((patch.patch_id, date))
        if date == 20190111:
            return masks.DateResult(item_id="", scl=None, reason=masks.NO_ITEM)
        scl = np.full((128, 128), 4, dtype=np.uint8)
        scl[:, :64] = 9
        b04 = np.full((128, 128), date % 100, dtype=np.uint16)
        return masks.DateResult(item_id=f"S2_{date}", scl=scl, b04=b04)

    return fetch


def test_run_writes_sidecars_and_resumes(tmp_path) -> None:
    patches = [masks.Patch(pid, "t30uxv", EPSG, *ORIGIN) for pid in (1, 2)]
    dates = {1: [20190101, 20190111], 2: [20190121]}
    out, b04_out = tmp_path / "scl", tmp_path / "b04"
    calls: list[tuple[int, int]] = []
    assert masks.run(patches, dates, out, _fake_fetch(calls), b04_out) == 2
    assert len(calls) == 3

    sidecar = read_sidecar(out / "1.npz")
    assert sidecar.scl_item.tolist() == ["S2_20190101", ""]
    assert sidecar.reason.tolist() == ["", masks.NO_ITEM]
    assert not sidecar.valid[1].any()
    assert sidecar.valid[0, :, 64:].all()
    assert not sidecar.valid[0, :, :64].any()
    with np.load(b04_out / "1.npz") as archive:
        assert archive["b04"][:, 0, 0].tolist() == [1, 0]

    (out / "2.npz").write_bytes(b"truncated")
    calls.clear()
    assert masks.run(patches, dates, out, _fake_fetch(calls), b04_out) == 1
    assert calls == [(2, 20190121)]
    assert masks.run(patches, dates, out, _fake_fetch(calls), b04_out) == 0


def test_dry_run_lists_pending_queries_without_network(tmp_path, monkeypatch, capsys) -> None:
    index = tmp_path / "patches.csv"
    index.write_text(
        "patch_id,fold,official_split,gb_split,tile,epsg,west,north\n"
        f"1,1,train,train,t30uxv,{EPSG},{ORIGIN[0]},{ORIGIN[1]}\n"
        f"2,5,test,test,t30uxv,{EPSG},{ORIGIN[0]},{ORIGIN[1]}\n"
    )
    features = [
        {"properties": {"ID_PATCH": pid, "dates-S2": {"1": 20190111, "0": 20190101}}}
        for pid in (1, 2)
    ]
    metadata = tmp_path / "metadata.geojson"
    metadata.write_text(json.dumps({"features": features}))
    out = tmp_path / "scl"
    write_sidecar(out / "1.npz", _sidecar([20190101, 20190111]))

    def no_network(**_: object) -> masks.Fetch:
        raise AssertionError("dry run must not open the catalog")

    monkeypatch.setattr(masks, "make_planetary_computer_fetch", no_network)
    argv = ["--index", str(index), "--metadata", str(metadata), "--out", str(out), "--dry-run"]
    masks.main(argv)
    assert capsys.readouterr().out.splitlines() == [
        "2\t2019-01-01\t30UXV",
        "2\t2019-01-11\t30UXV",
    ]
    with pytest.raises(ValueError, match="not in"):
        masks.main([*argv, "--patch-ids", "3"])


def _item(item_id: str) -> SimpleNamespace:
    assets = {band: SimpleNamespace(href=f"{item_id}/{band}") for band in ("SCL", "B04")}
    return SimpleNamespace(id=item_id, assets=assets)


def test_combine_items_merges_partial_same_day_coverage() -> None:
    # Two datastrips of one day: the latest id covers only the left half, the other the right.
    left = np.zeros((128, 128), dtype=np.uint8)
    left[:, :64] = 9
    right = np.zeros((128, 128), dtype=np.uint8)
    right[:, 48:] = 4
    windows = {"S2_B/SCL": left, "S2_A/SCL": right, "S2_B/B04": left + 100, "S2_A/B04": right + 200}
    patch = masks.Patch(1, "t30uxv", EPSG, *ORIGIN)
    result = masks.combine_items(
        [_item("S2_A"), _item("S2_B")], patch, with_b04=True, read=lambda href, _: windows[href]
    )
    assert result.item_id == "S2_B,S2_A"
    assert result.reason == ""
    np.testing.assert_array_equal(result.scl[:, :64], 9)
    np.testing.assert_array_equal(result.scl[:, 64:], 4)
    np.testing.assert_array_equal(result.b04[:, :64], 109)
    np.testing.assert_array_equal(result.b04[:, 64:], 204)

    empty = {"S2_B/SCL": np.zeros_like(left), "S2_A/SCL": np.zeros_like(left)}
    result = masks.combine_items(
        [_item("S2_A"), _item("S2_B")], patch, with_b04=False, read=lambda href, _: empty[href]
    )
    assert result.reason == masks.NO_DATA_IN_FOOTPRINT
    assert result.item_id == "S2_B,S2_A"
    assert not scl_to_valid(result.scl).any()
    assert masks.combine_items([], patch, with_b04=False).reason == masks.NO_ITEM


def test_coregistration_correlation_detects_shift() -> None:
    rng = np.random.default_rng(0)
    fields = np.kron(rng.random((16, 16)), np.ones((8, 8)))
    noisy = fields + 0.01 * rng.standard_normal(fields.shape)
    valid = np.ones_like(fields, dtype=bool)
    valid[:, :8] = False
    aligned = coregistration_correlation(fields, 1000 + 2 * noisy, valid)
    shifted = coregistration_correlation(fields, np.roll(noisy, 4, axis=1), valid)
    assert aligned > 0.99
    assert shifted < aligned - 0.2
    with pytest.raises(ValueError, match="constant"):
        coregistration_correlation(fields, np.ones_like(fields))
