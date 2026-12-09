"""Tests for the study that rank-correlates intrinsic dimension with probe scores."""

from pathlib import Path

import pandas as pd
import pytest

from experiments import analyze_intrinsic_dim as analysis

#: (name, normalization, bands) -> (lPCA, linear accuracy)
Presets = dict[tuple[str, str, str], tuple[float, float]]


def _row(name: str, normalization: str, bands: str, **cells: object) -> dict[str, object]:
    return {
        "name": name,
        "normalization": normalization,
        "image_size": 224,
        "interpolation": "bilinear",
        "partition": "default",
        "bands": bands,
        "num_classes": 10,
        "res": None,
        "seed": 0,
        "config_hash": "0123abcd",
        **cells,
    }


def _write_results(results: Path, presets: Presets, dataset: str = "m-eurosat") -> None:
    scores, measures = [], []
    for (name, normalization, bands), (value, score) in presets.items():
        scores.append(
            _row(
                name,
                normalization,
                bands,
                dataset=dataset,
                method="linear",
                metric_name="accuracy",
                metric_value=score,
                model=f"geo_eval_harness.models.{name}",
                pool="cls" if name.endswith("_cls") else "mean",
                feature_dim=768,
            )
        )
        # Intrinsic-dimension rows predate the package rename and left ``pool`` empty.
        measures.append(
            _row(
                name,
                normalization,
                bands,
                dataset=dataset,
                method="intrinsic_dim",
                metric_name="id_lPCA_train",
                metric_value=value,
                model=f"torchgeo_bench.models.{name}",
                pool=None,
            )
        )
    for kind, rows in (("models", scores), ("intrinsic_dim", measures)):
        (results / kind).mkdir(parents=True)
        for name, frame in pd.DataFrame(rows).groupby("name"):
            frame.to_csv(results / kind / f"{name}.csv", index=False)


def test_pairs_join_across_package_rename_and_empty_pool(tmp_path: Path) -> None:
    _write_results(
        tmp_path,
        {
            ("vit_cls", "model_native", "rgb"): (4.0, 0.8),
            ("resnet", "model_native", "rgb"): (2.0, 0.6),
        },
    )

    pairs = analysis.load_pairs(tmp_path).set_index("name")

    assert pairs.loc["vit_cls", "pool"] == "cls"
    assert pairs.loc["resnet", "pool"] == "mean"
    assert pairs.loc["vit_cls", ["value", "score"]].tolist() == [4.0, 0.8]


def test_all_bands_read_as_rgb_where_the_dataset_ships_only_rgb(tmp_path: Path) -> None:
    _write_results(
        tmp_path,
        {
            ("all_only", "model_native", "all"): (2.0, 0.6),
            ("both", "model_native", "rgb"): (4.0, 0.8),
            ("both", "model_native", "all"): (9.0, 0.1),
            ("mixed", "bandspec_zscore", "rgb"): (1.0, 0.7),
            ("mixed", "model_native", "all"): (7.0, 0.95),
        },
        dataset="m-pv4ger",
    )
    # A score under ``rgb`` alone is another embedding: m-pv4ger's ``all`` orders the bands BGR.
    path = tmp_path / "models" / "all_only.csv"
    scores = pd.read_csv(path)
    pd.concat([scores, scores.assign(bands="rgb", metric_value=0.9)]).to_csv(path, index=False)

    pairs = analysis.load_pairs(tmp_path).set_index("name")

    assert sorted(pairs.index) == ["all_only", "both", "mixed"]
    assert set(pairs["bands"]) == {"rgb"}
    assert pairs.loc["all_only", ["value", "score"]].tolist() == [2.0, 0.6]
    assert pairs.loc["both", ["value", "score"]].tolist() == [4.0, 0.8]
    # The normalization preference outranks the band selector.
    assert pairs.loc["mixed", ["value", "score"]].tolist() == [7.0, 0.95]


def test_each_preset_keeps_one_normalization_and_copies_count_once(tmp_path: Path) -> None:
    _write_results(
        tmp_path,
        {
            ("a", "model_native", "rgb"): (5.0, 0.9),
            ("a", "bandspec_zscore", "rgb"): (2.0, 0.2),
            ("a", "identity", "rgb"): (1.0, 0.1),
            ("b", "bandspec_zscore", "rgb"): (3.0, 0.5),
            ("b_copy", "bandspec_zscore", "rgb"): (3.0, 0.5),
        },
    )

    pairs = analysis.load_pairs(tmp_path)

    assert sorted(zip(pairs["name"], pairs["normalization"], strict=True)) == [
        ("a", "model_native"),
        ("b", "bandspec_zscore"),
    ]


def test_correlate_needs_enough_finite_presets_per_cell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(analysis, "N_BOOTSTRAP", 50)
    presets: Presets = {}
    for bands, finite in (("rgb", analysis.MIN_MODELS), ("all", analysis.MIN_MODELS - 1)):
        presets.update(
            {(f"m{i:02d}", "model_native", bands): (float(i), 0.5 + i / 100) for i in range(finite)}
        )
        presets[("nonfinite", "model_native", bands)] = (float("nan"), 0.9)
    _write_results(tmp_path, presets)
    pairs = analysis.load_pairs(tmp_path)

    table = analysis.correlate(pairs)

    # m-eurosat ships more than RGB, so its ``all`` pairs keep their own cell.
    assert set(pairs["bands"]) == {"all", "rgb"}
    assert table["bands"].tolist() == ["rgb"]
    row = table.iloc[0]
    assert (row["presets"], row["left_out"]) == (analysis.MIN_MODELS, 1)
    assert row["rho"] == pytest.approx(1.0)
    assert row["ci_low"] == pytest.approx(1.0)
    with pytest.raises(RuntimeError, match="presets"):
        analysis.correlate(pairs[pairs["bands"] == "all"])
    with pytest.raises(ValueError, match="more than one embedding"):
        analysis.correlate(pd.concat([pairs, pairs.iloc[[0]]]))


def test_rho_given_feature_dim_removes_the_width_ranks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(analysis, "N_BOOTSTRAP", 50)
    group = pd.DataFrame(
        {
            "name": [f"m{i}" for i in range(10)],
            "value": range(10),
            "score": [5, 4, 3, 2, 1, 10, 9, 8, 7, 6],
            "feature_dim": [64] * 5 + [128] * 5,
        }
    )

    summary = analysis.summarize(group)

    assert summary["rho"] == pytest.approx(0.515, abs=1e-3)
    assert summary["rho_given_feature_dim"] == pytest.approx(-1.0)
    assert analysis.summarize(group) == summary
