#!/usr/bin/env python3
"""Rank-correlate embedding intrinsic dimension with probe scores across presets.

Each pair joins an embedding's measurements in ``results/intrinsic_dim`` (intrinsic dimension and
spectrum of the training split) to its linear and KNN scores in ``results/models`` under the same
band selector. Train-only linear rows are left out, an empty ``pool`` reads as ``cls`` for presets
named ``*_cls`` and ``mean`` otherwise, and on datasets whose only bands are red, green, and blue a
pair under ``bands=all`` reads as ``rgb``; where the preset also has an ``rgb`` pair in the same
normalization, only that one is kept. Each preset then keeps one normalization per dataset and band
set: ``model_native``, else ``bandspec_zscore``, else ``identity``, even where that keeps an
``all`` pair over an ``rgb`` one. Presets whose measurements and scores on a dataset and band set
all equal another preset's are copies of one embedding there; only the first in name order is kept.
Spearman's rho is computed per dataset and band set; its 95% interval resamples presets with a
fixed seed per cell.
"""

import argparse
import functools
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from geo_eval_harness.datasets import get_bench_dataset_class
from geo_eval_harness.results import load_results, train_only_linear_rows
from geo_eval_harness.resume import KEY_COLS

logger = logging.getLogger(__name__)

#: One embedding: the resume key without the probe and its hash. ``model`` is left out because
#: intrinsic-dimension rows predate the package rename; ``name`` determines it.
EMBEDDING_COLS = [c for c in KEY_COLS if c not in ("method", "config_hash", "model")]
NORMALIZATION_ORDER = ("model_native", "bandspec_zscore", "identity")
PROBES = ("linear", "knn5")
SCORES = ("accuracy", "micro_mAP")
MIN_MODELS = 10
N_BOOTSTRAP = 2000


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _with_pooling(frame: pd.DataFrame) -> pd.DataFrame:
    pool = frame["pool"].astype("string").str.strip()
    preset = frame["name"].astype(str).str.endswith("_cls").map({True: "cls", False: "mean"})
    return frame.assign(pool=pool.where(pool.notna() & (pool != ""), preset))


def _scores(results_dir: Path) -> pd.DataFrame:
    scores = load_results(results_dir / "models")
    scores = scores[
        ~train_only_linear_rows(scores)
        & scores["method"].isin(PROBES)
        & scores["metric_name"].isin(SCORES)
    ]
    return (
        _with_pooling(scores)
        .groupby([*EMBEDDING_COLS, "method", "metric_name"], dropna=False, as_index=False)
        .agg(score=("metric_value", "mean"), feature_dim=("feature_dim", "first"))
        .rename(columns={"metric_name": "score_name"})
    )


def _measures(results_dir: Path) -> pd.DataFrame:
    measures = load_results(results_dir / "intrinsic_dim")
    return (
        _with_pooling(measures[measures["method"] == "intrinsic_dim"])
        .groupby([*EMBEDDING_COLS, "metric_name"], dropna=False, as_index=False)
        .agg(value=("metric_value", "mean"))
        .rename(columns={"metric_name": "measure"})
    )


@functools.cache
def _ships_only_rgb(dataset: str) -> bool:
    bands = get_bench_dataset_class(dataset).resolve_band_specs("all")
    return {band.name for band in bands} == {"red", "green", "blue"}


def _all_as_rgb(frame: pd.DataFrame, *columns: str) -> pd.DataFrame:
    """Relabel ``bands=all`` as ``rgb`` where the dataset's only bands are red, green, and blue.

    An embedding paired under both selectors in one normalization keeps its ``rgb`` pair.
    """
    alias = frame["bands"].eq("all") & frame["dataset"].map(_ships_only_rgb)
    frame = frame.assign(bands=frame["bands"].mask(alias, "rgb"))
    return frame[~(alias & frame.duplicated([*EMBEDDING_COLS, *columns], keep=False))]


def _one_normalization(pairs: pd.DataFrame) -> pd.DataFrame:
    order = pairs["normalization"].map({n: i for i, n in enumerate(NORMALIZATION_ORDER)})
    others = [c for c in EMBEDDING_COLS if c != "normalization"]
    return pairs[order == order.groupby([pairs[c] for c in others], dropna=False).transform("min")]


def _drop_copies(pairs: pd.DataFrame) -> pd.DataFrame:
    key = ["dataset", "bands", "name"]
    signatures = (
        pairs.sort_values(["method", "score_name", "measure"], kind="stable")
        .groupby(key, dropna=False)[["value", "score"]]
        .apply(lambda rows: rows.fillna(np.inf).to_numpy().tobytes())
        .rename("signature")
        .reset_index()
    )
    copies = signatures[signatures.duplicated(["dataset", "bands", "signature"])]
    logger.info("Dropped %d dataset cells of presets that copy another's embedding.", len(copies))
    return pairs[~pairs.set_index(key).index.isin(copies.set_index(key).index)]


def load_pairs(results_dir: Path) -> pd.DataFrame:
    """Return one row per embedding, probe score, and measurement."""
    measures = _measures(results_dir)
    scores = _scores(results_dir)
    scores = scores[scores["dataset"].isin(measures["dataset"])]
    pairs = scores.merge(measures, on=EMBEDDING_COLS)
    if pairs.empty:
        raise RuntimeError("No probe score shares an embedding with an intrinsic-dimension row.")
    measured = measures[EMBEDDING_COLS].drop_duplicates()
    matched = scores.merge(measured, on=EMBEDDING_COLS)
    logger.info("%d of %d probe scores have measurements.", len(matched), len(scores))
    paired = measured.merge(scores[EMBEDDING_COLS].drop_duplicates(), on=EMBEDDING_COLS)
    logger.info("%d of %d measured embeddings have probe scores.", len(paired), len(measured))
    # Alias only after the join: ``all`` and ``rgb`` can order the same bands differently, as on
    # m-pv4ger, so each measurement pairs with scores from its own band selector.
    pairs = _all_as_rgb(pairs, "method", "score_name", "measure")
    return _drop_copies(_one_normalization(pairs))


def _spearman(group: pd.DataFrame) -> float:
    return float(group["value"].corr(group["score"], method="spearman"))


def _preset_interval(group: pd.DataFrame) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    presets = list(group.groupby("name").indices.values())
    picks = (
        np.concatenate([presets[i] for i in rng.integers(len(presets), size=len(presets))])
        for _ in range(N_BOOTSTRAP)
    )
    draws = [_spearman(group.iloc[rows]) for rows in picks]
    low, high = np.nanquantile(draws, [0.025, 0.975])
    return float(low), float(high)


def _given_feature_dim(group: pd.DataFrame) -> float:
    ranks = group[["value", "score", "feature_dim"]].rank()
    if ranks["feature_dim"].isna().any():
        return float("nan")
    design = np.column_stack([np.ones(len(ranks)), ranks["feature_dim"].to_numpy()])
    value, score = (
        ranks[c].to_numpy() - design @ np.linalg.lstsq(design, ranks[c].to_numpy(), rcond=None)[0]
        for c in ("value", "score")
    )
    return float(np.corrcoef(value, score)[0, 1])


def summarize(group: pd.DataFrame) -> dict[str, float | int]:
    """Return Spearman's rho of measurement and score with its interval.

    ``rho_given_feature_dim`` is the rho left after a linear fit on the ranks of the embedding
    width.
    """
    low, high = _preset_interval(group)
    return {
        "presets": group["name"].nunique(),
        "median_value": float(group["value"].median()),
        "rho": _spearman(group),
        "ci_low": low,
        "ci_high": high,
        "rho_given_feature_dim": _given_feature_dim(group),
    }


def correlate(pairs: pd.DataFrame) -> pd.DataFrame:
    """Return one row per probe, score, measurement, dataset, and band set with enough presets.

    ``left_out`` counts presets whose measurement is not finite.
    """
    keys = ["method", "score_name", "measure", "dataset", "bands"]
    rows = []
    for key, group in pairs.groupby(keys):
        twins = sorted(group.loc[group["name"].duplicated(), "name"].unique())
        if twins:
            raise ValueError(f"Presets {twins} have more than one embedding in cell {key}.")
        finite = group[np.isfinite(group["value"])]
        if finite["name"].nunique() >= MIN_MODELS:
            row = dict(zip(keys, key, strict=True))
            row["left_out"] = group["name"].nunique() - finite["name"].nunique()
            rows.append({**row, **summarize(finite)})
    if not rows:
        raise RuntimeError(
            f"No dataset and band set has {MIN_MODELS} presets with a finite measurement."
        )
    return pd.DataFrame(rows)


def log_summary(table: pd.DataFrame) -> None:
    """Log the median rho and how many intervals lie above or below zero, per measurement."""
    summary = (
        table.assign(above=table["ci_low"] > 0, below=table["ci_high"] < 0)
        .groupby(["method", "score_name", "measure", "bands"])
        .agg(
            cells=("dataset", "size"),
            median_rho=("rho", "median"),
            ci_above_zero=("above", "sum"),
            ci_below_zero=("below", "sum"),
            median_rho_given_feature_dim=("rho_given_feature_dim", "median"),
        )
    )
    logger.info("\n%s", summary.to_string(float_format=lambda value: f"{value:.3f}"))


def main() -> None:
    """Write the correlations per dataset and band set and log their summary."""
    args = _parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    table = correlate(load_pairs(args.results_dir))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    log_summary(table)


if __name__ == "__main__":
    main()
