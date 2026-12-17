# geo-eval-harness

[![CI](https://github.com/torchgeo/geo-eval-harness/actions/workflows/ci.yaml/badge.svg)](https://github.com/torchgeo/geo-eval-harness/actions/workflows/ci.yaml)
[![codecov](https://codecov.io/gh/torchgeo/geo-eval-harness/branch/main/graph/badge.svg)](https://codecov.io/gh/torchgeo/geo-eval-harness)
[![PyPI version](https://img.shields.io/pypi/v/geo-eval-harness.svg)](https://pypi.org/project/geo-eval-harness/)
[![Python 3.12+](https://img.shields.io/pypi/pyversions/geo-eval-harness.svg)](https://pypi.org/project/geo-eval-harness/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/torchgeo/geo-eval-harness/blob/main/LICENSE)

We propose geo-eval-harness as a community informed and maintained evaluation harness for pretrained models in the Earth Observation (EO) domain. Following the Position Paper ["No One Knows the State-of-the-Art in Geospatial Foundation Models"](https://neurips.cc/virtual/2026/loc/atlanta/poster/140061), our goal is to provide more consistent and reproducible evaluations of models in EO. We make all the experimental results from this harness public on [this website](https://research.taylorgeospatial.org/satml-leaderboard/#/leaderboard). If you find any bugs, mistakes in results, or generally have comments or feedback, we encourage you to reach out via Issues or Pull Requests.

> **Note on the word "Leaderboard":** As pointed out by many publications, the performance of current EO models can vary across many dimensions, such as sensor, resolution, available bands, choice of probing model (knn vs linear head) etc. Furthermore, aggregating many results across many datasets and tasks always caries assumptions that have implications for final rankings and are sensitive to different kind of changes (included datasets, dataset weightings, even included baselines). For this reason, we are referring to the results as evolving or living LeaderboardS to highlight that "SOTA" performance in EO is perhaps impossible to establish with a single ranking but nevertheless use rankings to provide a certain structure to the results that should always be read in sufficient context. A more elaborate and structured discussion about benchmarking can be found in [The Emerging Science of Machine Learning Benchmarks by Moritz Hardt](https://mlbenchmarks.org).

**[Documentation](https://torchgeo.org/geo-eval-harness/)** · **[Contribute a model](https://torchgeo.org/geo-eval-harness/user/eval_own_model.html#add-your-model-to-the-catalog)** · **[Contribute a dataset](https://torchgeo.org/geo-eval-harness/user/contribute_dataset.html)**

- Image classification defaults to KNN-5 and logistic regression over frozen embeddings, and also supports few-shot linear probing (`few_shot`).
- Segmentation supports frozen backbones, LoRA, and full fine-tuning with linear, patch-linear, convolutional, FPN, DPT, UPerNet, and U-Net heads.
- Runs append results to CSV files, and `--resume` skips completed evaluations whose effective configuration matches.
- To evaluate your own model locally, see [Run your own model with the harness](https://torchgeo.org/geo-eval-harness/user/eval_own_model.html).

## Installation

```bash
pip install geo-eval-harness
```

For development:

```bash
git clone https://github.com/torchgeo/geo-eval-harness
cd geo-eval-harness
uv sync --extra dev
```

With a `pip` install, run `geo-eval-harness` directly in that environment. In contrast, `uv sync` manages a separate `.venv` inside the checkout, so prefix the commands below with `uv run` (or activate `.venv`) to ensure you run the checkout rather than another installation.

Requires Python 3.12+ and runs on **Linux**, **macOS**, and **Windows**.

The Python package is `geo_eval_harness`; use `import geo_eval_harness` and `python -m geo_eval_harness`. TerraTorch models require the separate [source installation](https://torchgeo.org/geo-eval-harness/user/installation.html#terratorch-models).

## Download a dataset

Download `eurosat-spatial` (EuroSAT with spatially disjoint splits) for the first run. Run the benchmark from the same working directory so it finds `./data/`.

```bash
geo-eval-harness download eurosat-spatial
```

## Run a basic experiment

Random Convolutional Features (RCF) need no pretrained weights. By default, runs append to `results/models/<model name>.csv`, where a checkout keeps reference results. The installed package does not include those rows. Use a separate output directory for local runs:

```bash
geo-eval-harness run --model rcf --dataset eurosat-spatial --batch-size 8 --output-dir outputs/quickstart
```

Open `outputs/quickstart/models/rcf.csv`. For `eurosat-spatial`, `metric_value` is the fraction of test images classified correctly, reported separately for `knn5` and `linear`. See the [Quickstart](https://torchgeo.org/geo-eval-harness/user/quickstart.html) to inspect the confidence bounds and resume an interrupted run.

## Other datasets and models

For other runs, choose a collection or an individual dataset by its catalog name:

```bash
geo-eval-harness download geobench_v2
geo-eval-harness download flair2
geo-eval-harness download resisc45
geo-eval-harness download openearthmap-sar
```

Hugging Face archive downloads use pinned commits and SHA-256 manifests in [`src/geo_eval_harness/checksums/`](https://github.com/torchgeo/geo-eval-harness/tree/main/src/geo_eval_harness/checksums). See the [dataset guide](https://torchgeo.org/geo-eval-harness/user/datasets.html) for download sources, splits, bands, and licenses.

To try a pretrained backbone on the same data, run ResNet-50. It may download weights on first use.

```bash
# Inspect available presets and datasets without loading ML dependencies
geo-eval-harness models
geo-eval-harness datasets

# A single dataset with a pretrained ImageNet ResNet-50
geo-eval-harness run --model timm/resnet50 --dataset eurosat-spatial --output-dir outputs/quickstart
```

By default, `run` prefers the current CUDA device, then MPS, then CPU. Use `--device cpu` to select CPU explicitly.

```bash
# Linear-only probing, with explicit flags overriding the YAML
geo-eval-harness run --config docs/examples/image-run.yaml --methods linear --device cpu --output-dir outputs/quickstart

# Validate selections without loading a model or dataset
geo-eval-harness run --model rcf --dataset eurosat-spatial --batch-size 8 --dry-run
```

The `docs/examples/` paths refer to a repository checkout. For an installed package, save a linked example locally and pass its path to `--config`. See [`image-run.yaml`](https://github.com/torchgeo/geo-eval-harness/blob/main/docs/examples/image-run.yaml) for an image configuration and `run --config-help` for the JSON schema. Omitted settings inherit
model and dataset defaults; explicit YAML values override them, and supplied
flags override YAML. This includes explicit `false`, `null`, and `[]`.

`geo-eval-harness`, `python -m geo_eval_harness`, and `python -m geo_eval_harness.cli` expose the same commands.

## Measure encoder cost

The standalone `profile` command measures one fixed **real dataset batch** and writes JSON to stdout by default. The `flops` command uses **synthetic inputs**, does not load dataset samples, and appends compute measurements to a CSV:

```bash
geo-eval-harness profile --model rcf --dataset eurosat-spatial --device cpu \
  --batch-size 8 --warmup 1 --measurements 5 > profile.json

geo-eval-harness flops --model rcf --device cpu --band-configs rgb \
  --seg-heads --output results/my_compute_cost.csv
```

`run`, `flops`, and `profile` share `--output-dir` for a common output root and `--output` for an exact file path that takes precedence. Image runs retain their `models/`, `profiles/`, `intrinsic_dim/`, and `few_shot/` subdirectories. Standalone profiling writes `profile.json` beneath an explicit output root.

Both accept `--config` and `--dry-run`. See
[`docs/examples/profile.yaml`](https://github.com/torchgeo/geo-eval-harness/blob/main/docs/examples/profile.yaml),
[`docs/examples/flops.yaml`](https://github.com/torchgeo/geo-eval-harness/blob/main/docs/examples/flops.yaml), and the
[configuration reference](https://torchgeo.org/geo-eval-harness/user/configuration.html).
Within `run`, the optional `profile` and `intrinsic_dim` passes apply only to classification datasets. They write separate per-model CSVs unless `output.file` combines them.

## Handcrafted classification baseline

The handcrafted model adds deterministic spectral and spatial measurements to the ImageStats baseline. The `handcrafted_level1`, `handcrafted_level2`, and `handcrafted_level3` presets select cumulative feature sets; `handcrafted` defaults to level 2. Feature width depends on the input bands and available spectral indices.

Unlike the ordinary `geo-eval-harness run` CLI, the sweep runner in `experiments/run_handcrafted.py` requires a CUDA device (except with `--dry-run` or `--report-only`). To run a bounded sweep from this checkout on one dataset without downloading the entire classification catalog, download `eurosat` and pass `--datasets` alongside a separate output directory:

```bash
python -m geo_eval_harness download eurosat
python experiments/run_handcrafted.py --datasets eurosat --output-dir outputs/handcrafted-eurosat
```

When `--datasets` is omitted, the sweep runs ImageStats as level 0 alongside every classification protocol in the current dataset catalog, so all registered classification datasets must be downloaded under `data/` beforehand. Across every dataset in the sweep, it uses all bands with identity input normalization, 224-pixel resizing, KNN-5, validation-selected C, train-plus-validation final refit, and 200 bootstrap draws.

By default, the sweep writes to `results/models/handcrafted_level*.csv` and a local `imagestats_handcrafted_control.csv` control file (the committed reference results in `results/models/` keep `handcrafted_level{1,2,3}.csv` alongside `imagestats.csv`), while feature lists and completion status are saved under `outputs/handcrafted/`. Resume skips matching completed rows, and a missing linear or KNN result is reported as a failure. Summaries, including `--report-only`, select rows matching the requested datasets and configuration hashes, because `--devices` only controls execution and is excluded from the hash.

Pass `--levels 1 2`, `--datasets eurosat resisc45`, or `--dry-run` to narrow a sweep. Because the extractor is also a regular model preset, you can run it on CPU or GPU through the standard CLI:

```bash
python -m geo_eval_harness run --model handcrafted_level2 \
  --dataset eurosat --bands all --normalization none \
  --output-dir outputs/handcrafted-smoke
```

All four presets default to all bands and identity normalization. Custom YAML can set `model: {name: handcrafted, kwargs: {level: 3}}`; preprocessing belongs under `input`, not constructor kwargs.

<!-- skip-on-docs-landing-start -->

## Learn more

- **[Documentation](https://torchgeo.org/geo-eval-harness/)** — configuration, models, datasets, evaluation methods, results, and contributor guides.
- **[AGENTS.md](https://github.com/torchgeo/geo-eval-harness/blob/main/AGENTS.md)**
  — contributor guide and style.

<!-- skip-on-docs-landing-end -->

## Citation

If you use geo-eval-harness in your research, please cite our [paper](https://arxiv.org/abs/2611.33990):

```bibtex
@misc{lehmann2026geoeval,
      title={geo-eval-harness: An Evaluation Harness for Geospatial Foundation Models},
      author={Nils Lehmann and Caleb Robinson and Isaac Corley and Jennifer Marcus and Inbal Becker-Reshef and Juan M. Lavista Ferres and Hannah Kerner},
      year={2026},
      eprint={2611.33990},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2611.33990},
}
```

To cite the software itself:

```bibtex
@misc{geoevalharness,
  title  = {geo-eval-harness: A lightweight benchmarking framework for geospatial foundation models},
  author = {geo-eval-harness Contributors},
  year   = {2026},
  note   = {Software},
  url    = {https://github.com/torchgeo/geo-eval-harness}
}
```

## License

[MIT](https://github.com/torchgeo/geo-eval-harness/blob/main/LICENSE).
