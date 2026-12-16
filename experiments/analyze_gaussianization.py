#!/usr/bin/env python
"""Print Markdown tables of each transform's accuracy change relative to raw embeddings."""

import argparse
import sys
from pathlib import Path

import pandas as pd

INPUT = Path(__file__).resolve().parents[1] / "results" / "gaussianization.csv"
TRANSFORMS = ["zscore", "l2", "whiten", "gauss", "gauss_rewhiten", "l2_gauss"]

EVALUATORS = [
    ("knn5", "all"),
    ("knn20_cos", "all"),
    ("kernel", "all"),
    ("linear", "all"),
    ("fs_linear", "1"),
    ("fs_linear", "5"),
    ("fs_linear", "20"),
    ("fs_centroid", "5"),
]


def _column(evaluator: str, shots: str) -> str:
    return evaluator if shots == "all" else f"{evaluator}@{shots}"


def _markdown(frame: pd.DataFrame, fmt: str) -> str:
    header = [frame.index.name or "", *frame.columns]
    lines = ["| " + " | ".join(header) + " |", "|---" * len(header) + "|"]
    for label, row in frame.iterrows():
        lines.append("| " + " | ".join([str(label), *(format(v, fmt) for v in row)]) + " |")
    return "\n".join(lines)


def tables(results: pd.DataFrame) -> str:
    """Return per-model and mean-delta tables for each dataset in ``results``."""
    results = results.assign(shots=results["shots"].astype(str))
    results["column"] = [
        _column(e, s) for e, s in zip(results["evaluator"], results["shots"], strict=True)
    ]
    columns = [_column(e, s) for e, s in EVALUATORS]
    wide = results.pivot_table(
        index=["dataset", "model", "transform"], columns="column", values="accuracy"
    )[columns]
    out = []
    for dataset, frame in wide.groupby(level="dataset", sort=False):
        frame = frame.droplevel("dataset")
        raw = frame.xs("raw", level="transform")
        delta = 100 * (frame - raw.reindex(frame.index, level="model"))
        absolute = 100 * raw
        out.append(f"\n## {dataset} ({len(raw)} models)\n\nRaw accuracy (%):\n")
        out.append(_markdown(absolute, ".1f"))
        out.append("\n\nMean change vs raw (points):\n")
        mean = (
            delta.drop(index="raw", level="transform")
            .groupby(level="transform")
            .mean()
            .loc[TRANSFORMS]
        )
        out.append(_markdown(mean, "+.1f"))
        out.append("\n\nChange vs raw for the paper's transform (points):\n")
        out.append(_markdown(delta.xs("gauss", level="transform"), "+.1f"))
        out.append("\n")
    return "\n".join(out)


def main() -> int:
    """Print the tables for ``--input``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT)
    args = parser.parse_args()
    sys.stdout.write(tables(pd.read_csv(args.input)) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
