"""Check reference split sizes against available datasets; skip missing data."""

from pathlib import Path

import pytest

from geo_eval_harness.datasets import get_bench_dataset_class
from tests.support.data import require_dataset_data

# V1 counts come from data/classification_v1.0/<name>/default_partition.json.
# V2 counts come from len(...) on each upstream geobench_v2.datasets.GeoBench<X> split.
# EuroSAT uses torchgeo split-file counts: 27000 images split 60/20/20.
# RESISC45 uses torchgeo split-file counts: 31500 images split 60/20/20.
# UCMerced uses torchgeo split-file counts: 2100 images split 60/20/20.
# HOTOSM buildings: the 5k benchmark train subset (default partition), official val/test rows.
# Open Cities: the fixed 10k benchmark train subset (default partition), official val/test rows.
# LoveDA uses the checked-in carve of official Train and the official Val release as test.
# OSCD post counts 256-pixel tiles of its fixed city splits.
# PLANTEUR uses the official splits/443.json and splits/loio.json patch lists.
# Kelp counts are blocks times years; the NAIP set keeps the windows that hold a clear hand label.
EXPECTED_SIZES: dict[str, dict[str, int]] = {
    "kelp-same-coast": {"train": 304, "val": 44, "test": 54},
    "kelp-new-coasts": {"train": 304, "val": 44, "test": 318},
    "kelp-new-coasts-naip": {"train": 304, "val": 44, "test": 159},
    "infrabench-cls": {"train": 13087, "val": 2856, "test": 2813},
    "m-eurosat": {"train": 2000, "val": 1000, "test": 1000},
    "m-forestnet": {"train": 6464, "val": 989, "test": 993},
    "m-so2sat": {"train": 19992, "val": 986, "test": 986},
    "m-pv4ger": {"train": 11814, "val": 999, "test": 999},
    "m-brick-kiln": {"train": 15063, "val": 999, "test": 999},
    "m-bigearthnet": {"train": 20000, "val": 1000, "test": 1000},
    "benv2": {"train": 20000, "val": 4000, "test": 4000},
    "treesatai": {"train": 4000, "val": 1000, "test": 2000},
    "so2sat": {"train": 19992, "val": 986, "test": 986},
    "forestnet": {"train": 6464, "val": 989, "test": 993},
    "caffe": {"train": 4000, "val": 1000, "test": 2000},
    "burn_scars": {"train": 524, "val": 160, "test": 120},
    "cloudsen12": {"train": 4000, "val": 535, "test": 975},
    "dynamic_earthnet": {"train": 700, "val": 100, "test": 200},
    "flair2": {"train": 4049, "val": 1022, "test": 3022},
    "fotw": {"train": 4000, "val": 1000, "test": 2000},
    "kuro_siwo": {"train": 4000, "val": 1000, "test": 2000},
    "pastis": {"train": 1455, "val": 482, "test": 496},
    "spacenet2": {"train": 5186, "val": 1461, "test": 2961},
    "spacenet7": {"train": 3500, "val": 652, "test": 1152},
    "eurosat": {"train": 16200, "val": 5400, "test": 5400},
    "eurosat-sar": {"train": 16200, "val": 5400, "test": 5400},
    "eurosat-sar-spatial": {"train": 16200, "val": 5400, "test": 5400},
    "resisc45": {"train": 18900, "val": 6300, "test": 6300},
    "ucmerced": {"train": 1260, "val": 420, "test": 420},
    "eurosat-spatial": {"train": 16200, "val": 5400, "test": 5400},
    "aid": {"train": 6000, "val": 2000, "test": 2000},
    "eurosat-l": {"train": 16200, "val": 5400, "test": 5400},
    "eurosat-l-spatial": {"train": 16200, "val": 5400, "test": 5400},
    "bigearthnet-l": {"train": 269695, "val": 123723, "test": 125866},
    "lc100-l": {"train": 5181, "val": 1727, "test": 1726},
    "hotosm_buildings": {"train": 5000, "val": 7237, "test": 7236},
    "openearthmap-sar": {"train": 4333, "val": 210, "test": 490},
    "open_cities": {"train": 10000, "val": 11236, "test": 22408},
    "loveda": {"train": 2269, "val": 253, "test": 1669},
    "oscd-post": {"train": 119, "val": 31, "test": 69},
    "planteur": {"train": 1896, "val": 411, "test": 443},
    "planteur_loio_guadeloupe": {"train": 1750, "val": 265, "test": 735},
    "planteur_loio_martinique": {"train": 1950, "val": 250, "test": 550},
    "planteur_loio_guyane": {"train": 1960, "val": 284, "test": 506},
    "planteur_loio_reunion": {"train": 1720, "val": 217, "test": 813},
    "planteur_loio_mayotte": {"train": 2296, "val": 314, "test": 140},
}


@pytest.mark.slow
@pytest.mark.parametrize("dataset_name", sorted(EXPECTED_SIZES))
def test_split_sizes(dataset_name: str) -> None:
    require_dataset_data(dataset_name)
    bench_cls = get_bench_dataset_class(dataset_name)
    bench = bench_cls()
    expected = EXPECTED_SIZES[dataset_name]

    actual = {
        split: len(bench.get_dataset(split, bands=tuple(bench.rgb_bands)))
        for split in ("train", "val", "test")
    }

    assert bench.split_sizes == expected
    assert actual == expected, (
        f"{dataset_name}: split sizes diverge from reference. expected={expected}, got={actual}"
    )


def test_require_dataset_data_looks_where_each_loader_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    for directory in ("aid", "geobenchv2/caffe", "classification_v1.0_wds/m-eurosat"):
        (tmp_path / "data" / directory).mkdir(parents=True)
    for name in ("aid", "caffe", "m-eurosat"):
        try:
            require_dataset_data(name)
        except pytest.skip.Exception as error:  # allow-except: a skip is the regression under test
            pytest.fail(str(error))
    with pytest.raises(pytest.skip.Exception, match="kuro_siwo"):
        require_dataset_data("kuro_siwo")
