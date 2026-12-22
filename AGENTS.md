# AGENTS.md

Guidelines for AI coding agents working in the geo-eval-harness repository.

## Task Index

Use these repository-relative guides and files as the authoritative reference for each task:

- **Run an experiment or configure YAML:** start with [Quickstart](docs/user/quickstart.rst), [Configuration](docs/user/configuration.rst), and the runnable examples in [docs/examples/](docs/examples/) ([image-run.yaml](docs/examples/image-run.yaml), [profile.yaml](docs/examples/profile.yaml), [flops.yaml](docs/examples/flops.yaml)).
- **Interpret metrics, CSVs, and resume keys:** read [Methodology](docs/user/methodology.rst) and [Results format](docs/user/results-format.rst).
- **Check installation and optional extras:** read [Installation](docs/user/installation.rst) and [pyproject.toml](pyproject.toml).
- **Evaluate your own model privately:** follow [Run your own model with the harness](docs/user/eval_own_model.rst) and start from [contrib_template.py](src/geo_eval_harness/models/contrib_template.py).
- **Add a model to the repository catalog:** follow [Add your model to the catalog](docs/user/eval_own_model.rst#add-your-model-to-the-catalog) (in the same unified guide), check [Segmentation layers](docs/user/segmentation-layers.md) and [Models](docs/user/models.rst), and use the model PR template at [.github/PULL_REQUEST_TEMPLATE/add_model.md](.github/PULL_REQUEST_TEMPLATE/add_model.md).
- **Add a dataset:** follow [Add a Dataset](docs/user/contribute_dataset.rst) and check [Datasets](docs/user/datasets.rst).
- **Inspect full benchmark studies:** browse [experiments/](experiments/), including [run_main_experiments.py](experiments/run_main_experiments.py) and [run_handcrafted.py](experiments/run_handcrafted.py).

## Adding models and datasets

### Adding a model (private vs. catalog)

- **Private evaluation (stop after local CSVs):** copy [contrib_template.py](src/geo_eval_harness/models/contrib_template.py), subclass `BenchModel`, and implement `_forward_patch_features` (leave `forward_patch_features` intact so normalization runs once). Point `model.target` in a local YAML file at your class, set `output.directory` to a scratch folder outside `results/`, check the config with `--dry-run`, and verify loaded checkpoint weights against the upstream encoder before trusting scores.
- **Catalog contribution:** move the wrapper into `src/geo_eval_harness/models/`, export the class alphabetically in `src/geo_eval_harness/models/__init__.py`, and add a packaged preset at `src/geo_eval_harness/conf/model/<selector>.yaml`. Remove `model.target` from your run YAML so packaged preset defaults apply. Pretrained weights must download automatically from a public URL without authentication and be verified with a SHA-256 checksum; on Hugging Face, also pin to a full commit hash via `geo_eval_harness.hub.fetch_pinned_file`. If the model needs new dependencies, declare an optional extra under `[project.optional-dependencies]` in `pyproject.toml`, add it to `all`, keep imports lazy inside the wrapper, and run `uv lock`.
- **Model tests and docs:** add fast offline tests (`pretrained=False`, real dataset `BandSpec` lists, exact `(B, K)` output shapes, rejected bands/normalizations, and `SegmentationProbe` checks for spatial models) plus a `@pytest.mark.slow` checkpoint-parity test in `tests/test_<model>.py`. Update `docs/user/models.rst`, `docs/api/models.rst`, and `docs/user/changelog.rst`, commit benchmark rows only to `results/models/<model name>.csv`, and complete [.github/PULL_REQUEST_TEMPLATE/add_model.md](.github/PULL_REQUEST_TEMPLATE/add_model.md).

### Adding a dataset

- **Wrapper and registration:** subclass `BenchDataset` (or `_V1Dataset` / `_V2Dataset`) in `src/geo_eval_harness/datasets/`, returning raw `float32` image tensors that honor the requested band order (keeping classification labels and segmentation masks in their integer target dtypes). Register the entry in `_REGISTRY_SPEC` inside `src/geo_eval_harness/datasets/loading.py` and export the class name alphabetically in `src/geo_eval_harness/datasets/__init__.py` without a top-level import.
- **Download, band stats, and geography:** connect `DatasetEntry.download` to an existing target, a new `download_<name>` function in `src/geo_eval_harness/download.py`, or `_V2_SOURCES` plus checksums for V2. After downloading into `data/`, measure train-split stats with `scripts/compute_band_statistics.py` (pass `--ignore-index <value>` when segmentation masks mark nodata pixels, and copy only `mean`, `std`, `min`, `max` so optical `wavelength_um` and any confirmed `unit` stay intact). Generate and commit both `<name>.json` and `index.json` under `src/geo_eval_harness/_static/_dataset_geography/` via `scripts/extract_dataset_geography.py` (if the dataset has no coordinates, add its confirmed reason to `NO_GEO` in `src/geo_eval_harness/geography.py` first).
- **Dataset tests and docs:** add offline unit tests with tiny local fixtures in `tests/test_<dataset>.py`, add split counts to `EXPECTED_SIZES` in `tests/test_split_sizes.py`, and run the downloaded-data check locally (for example `pytest --no-cov tests/test_split_sizes.py -m slow -k eurosat-spatial`, replacing `eurosat-spatial` with your dataset name). Run a scratch `--output-dir` smoke test without modifying tracked CSVs under `results/models/`, and update `docs/user/datasets.rst`, `docs/api/datasets.rst`, and `docs/user/changelog.rst`.

## Project Overview

**geo-eval-harness** is a Python benchmarking framework for evaluating geospatial foundation models on GeoBench datasets (V1 and V2). It uses PyTorch and strict Pydantic configuration with explicit CLI flags and YAML, and provides KNN-5, linear probing, and segmentation (mIoU) evaluation with bootstrapped confidence intervals. Legacy `key=value` and `+key=value` overrides are rejected.

### Key Features
- **Resume Mode**: Skip already-computed experiments when interrupted/restarted
- **Atomic CSV Writes**: Results appended with file locking for parallel job safety
- **GeoBench V1 & V2**: Classification and segmentation benchmark datasets

### Key Directories

```
src/geo_eval_harness/        # Main source package (importable as geo_eval_harness)
  ├── cli.py               # Unified CLI: run/models/datasets/download/profile/flops
  ├── commands/            # Lazy command handlers, runtimes, and argument definitions
  ├── main.py              # Benchmark runner (classification + segmentation)
  ├── config/              # Python schemas, preset resolution, and catalog discovery
  ├── mlm.py               # STAC MLM model metadata export
  ├── resume.py            # config_hash-based resume/skip logic
  ├── results.py            # EvaluationResult schema + atomic per-model CSV writes
  ├── download.py          # Dataset downloads (all registered GeoBench, torchgeo, and HF datasets)
  ├── hub.py               # Exact-commit Hugging Face downloads verified against checksums/*.sha256
  ├── datasets/            # Per-dataset BenchDataset wrappers + V1/V2 base classes
  ├── linear.py            # Custom LogisticRegression (PyTorch-based)
  ├── knn.py               # Exact PyTorch KNN (CPU/CUDA/MPS)
  ├── segmentation_task.py # Segmentation task solver
  ├── segmentation_probe.py# Hook-based segmentation probe
  ├── conf/                # Config YAMLs (packaged inside the source tree)
  └── models/              # Model implementations (interface.py, timm.py, torchgeo_models.py, etc.)
data/                      # Datasets always live here (relative to CWD, untracked)
  ├── classification_v1.0_wds/ # GeoBench V1 JSON-metadata shards
  ├── classification_v1.0/ # Custom V1 HDF5 with JSON metadata
  ├── geobenchv2/          # GeoBench V2
  └── eurosat/             # torchgeo EuroSAT
docs/                      # Documentation sources, including runnable examples/
experiments/               # Runnable benchmark studies, their analysis, and the shared GPU runners
results/                   # Benchmark result CSVs
scripts/                   # Maintenance, dataset preparation, diagnostics, and results generation
tests/                     # Test suite (pytest)
pyproject.toml             # Project config, dependencies, tool settings
```

### Where scripts belong

Use the `geo-eval-harness` CLI for single-model, YAML-configured, and scratch experiments. In contrast, `experiments/` holds full runnable benchmark studies and their analysis, along with the GPU job runners they share (`_runner.py` for classification studies, `_seg_sweep_common.py` for segmentation sweeps). A study imports its runner as a plain sibling module (`from _runner import ...`) and is invoked as a file, for example `python experiments/run_main_experiments.py --devices 0 1`.

Do not run full study scripts casually. For example, `python experiments/run_main_experiments.py --help` accepts only `--devices`; it has no `--dry-run` or dataset filter and launches every configured model across all registered datasets. Where a study script supports bounded runs (such as `experiments/run_handcrafted.py`, which accepts `--datasets`, `--levels`, `--output-dir`, and `--dry-run`), check `--help` first and pass a scratch output directory.

`scripts/` holds everything that maintains the repository rather than producing benchmark numbers: dataset preparation, diagnostics, and results generation. These are standalone entry points run as `python scripts/<name>.py`.

Both directories compute the repository root from `__file__`, so check the `parents[...]` index when adding or moving a file.

## Contributing: Commits, PRs, and Splitting Changes

Most contributors here are driving an AI coding agent and may not write Python day to day themselves — that's fine, but it means the PR is often the only thing a human reviewer has to go on. Optimize for a reviewer who wants to understand *and approve* a change in one pass, not one who has to reconstruct what happened from a wall of text or untangle five unrelated edits from one diff.

**One PR per logical change, each with its own tests.** If an agent's exploration turns up more than one fix, bug, or improvement, that's multiple PRs, not one. Bundling unrelated changes together forces a reviewer to approve or block all of them as a set, and it flattens the changelog — a small, real bug fix deserves its own commit/PR so it shows up as its own trackable entry in history, not a buried line in something else's diff. If change B only makes sense on top of change A (e.g. B extends a function A just added), stack B's PR on A's branch instead of merging them into one.

**Commit messages: one Conventional Commits subject line, nothing else.** `fix(models): handle missing coastal band` — no body, no bullet list, no restating the diff. Nobody reads commit bodies; the PR description is where context goes.

**PR descriptions: say what changed and why, in a few plain sentences.**
- No "Test plan" / "How I tested this" section unless the reviewer asks.
- No AI-assistance disclosure boilerplate.
- Don't restate the diff line by line — the diff is right there.
- Skip it if the code and a one-line summary already make the change obvious.

**Every PR should be independently reviewable.** A reviewer should be able to read the diff top to bottom, understand the change, check the tests cover it, and approve — without needing chat history, a linked doc, or a walkthrough. If a change needs more than a few sentences to explain *why* it's safe, that's a sign it should be split further or the code needs a comment (see below), not that the PR description needs to be longer.

**Minimal code comments.** Don't comment what the code already says. A comment earns its place only when it captures something the code can't: a non-obvious constraint, a citation for a magic number, a workaround for a specific upstream bug, or a "why not the obvious alternative" note. When in doubt, leave it out.

```python
# BAD: restates the line below
# increment the counter
count += 1

# GOOD: explains a non-obvious constraint
# Rounding avoids the downward bias from truncating positive wavelengths.
wavelength = int(round(wavelength_um))

# BEST: no comment on lines that are self explanatory
```

**Describe the current code, not its history.** Docs, docstrings, and comments state what the code does now. Don't narrate what it used to do, what changed, or which issue changed it: avoid "previously", "no longer", "used to", "now also", and issue numbers as timestamps such as "pre-#123". That context belongs in the commit subject and PR description. When behavior changes, rewrite the existing text to describe the new behavior instead of appending a note about the old one.

## Simplification Principles

Prioritize readability, clear ownership, and long-term maintainability. Evaluate simplification by how easily a contributor can understand and change the behavior.

- Implement shared behavior once. Search for equivalent helpers and inline logic across the repository, including implementations with different names. Reuse or extract the common mechanism, update every caller, and remove superseded copies.
- Keep each fact in one authoritative place and each module focused on a clear responsibility. Derive catalogs from definitions; separate metadata discovery from runtime loading and execution.
- Prefer typed, explicit interfaces with predictable results. Declare requirements and capabilities instead of guessing from names or tensor shapes. Reject unsupported input rather than silently ignoring it.
- Preserve meaningful differences between tasks and backends. Similar function names or signatures do not justify merging distinct behavior or hiding it behind a collection of flags.
- Resolve related input choices once. Keep transformed data, ordered metadata, and effective processing settings in agreement instead of reconstructing them independently in consumers.
- Verify behavior at the affected boundaries, including dataset and label semantics, preprocessing order, seeds, and result/resume identity. Document and test deliberate changes to those behaviors.
- Respect the compatibility scope agreed for the task. Do not assume a simplification permits breaking public APIs or stored results. When compatibility is explicitly out of scope, avoid shims that exist only to retain obsolete interfaces.

## Writing and Line Wrapping

Do not manually wrap any writing to a maximum line length unless Ruff requires it. This applies to prose, comments, docstrings, and issue or PR descriptions. Keep each paragraph or list item on one source line, and let the editor or renderer wrap it for display. Preserve structural line breaks in Markdown and code.

Use American English spelling (e.g. `meter`, `center`, `normalize`, `color`) in prose, comments, docstrings, and identifiers, except when matching an upstream dataset or library name.

## Environment Setup

Pick **one** supported environment workflow, because they manage *separate* environments:

```bash
# Option A: uv (canonical checkout workflow). Creates and manages .venv and ignores any active conda env:
uv sync --extra dev

# Option B: conda (via Makefile). Creates the geo-eval-harness conda env and already installs editable with [dev]:
make install
conda activate geo-eval-harness

# Option C: existing activated venv or conda environment with pip:
pip install -e ".[dev]"
```

With Option A (`uv sync`), prefix CLI and tool commands (`geo-eval-harness`, `pytest`, `ruff`, `ty`, `pre-commit`) with `uv run` or activate `.venv` so you invoke the checkout environment. With Option B or C in an activated environment, run those commands directly without `uv run`. Because `uv sync` targets `.venv` by default, a preceding `conda activate` does not change what `uv sync` installs into.

> Note: `uv sync` installs only the extras passed in that single command and removes unlisted extras, so combine extras in one call (for example `uv sync --extra dev --extra olmoearth`).

## Build/Lint/Test Commands

### Running Tests

```bash
pytest                                    # Unit + offline toy integrations, with coverage
pytest -m integration                     # Only offline integration tests
pytest tests/test_model_settings.py -v     # Run a single test file
pytest tests/test_model_settings.py::test_model_config_rejects_unknown_fields -v
pytest -k "eurosat-spatial" -v            # Run tests matching a pattern
pytest --no-cov                           # Skip coverage for faster iteration
pytest -m slow                            # Only downloaded-data/weight tests
pytest -m accuracy_check                  # Only model accuracy baselines
pytest -m geography                       # Only dataset-geography store checks
```

The default selection excludes `slow` and `accuracy_check`, not `integration` or `geography` (CI runs `geography` in one dedicated job instead of the OS/Python matrix). Offline integration tests run real algorithms on small, disjoint on-disk splits and exercise the canonical CLI entry points without downloading data or weights. All tests live under `tests/`; shared helpers go in `tests/support/`, never another test module.

Pytest-cov measures line and branch coverage, including Python subprocesses. `pytest` displays missing coverage and writes `coverage.xml`; `pytest --cov-report=html` also produces `htmlcov/`. Use `--no-cov` for targeted iteration. Tests all use the regular Ruff profile.

Only optional real-data tests skip for missing datasets. V1 slow tests use the JSON shards under `./data/classification_v1.0_wds`; V2 and EuroSAT use `./data/geobenchv2` and `./data/eurosat`. Present legacy pickle caches must be replaced, not skipped or unpickled.

### Linting and Formatting

Prefix these commands with `uv run` when using Option A (`.venv` not activated), or run them directly in an activated pip/conda environment:

```bash
ruff check .                   # Check for lint errors
ruff check . --fix             # Auto-fix lint errors
ruff format .                  # Format code
ty check                       # Type check
pre-commit run --all-files     # Lint, format, ty, vulture, explicit-except, and uv-lock hooks (what `make lint` invokes)
```

`pre-commit` covers the repository's lint, formatting, type-checking, dead-code (`vulture`), `explicit-except`, and `uv-lock` hooks, not all of CI. GitHub Actions (`.github/workflows/ci.yaml`) also runs the cross-platform `pytest` matrix, `geography` tests, `install` smoke tests, `uv audit --locked`, wheel packaging checks, and `lowest-direct` dependency resolution.

Pre-commit runs a local `uv-lock` hook, so editing `pyproject.toml` without re-locking fails CI. Run `uv lock` (or `pre-commit run --all-files`) after any dependency change.

A second local hook, `explicit-except`, rejects any `except` clause that does not carry a `# allow-except: <reason>` comment. This is the mechanism behind the "no bare-`Exception` catches" rule below; when a recovery path is genuinely correct, annotate it, for example `except PackageNotFoundError:  # allow-except: source-only imports before package installation`.

### Downloading Datasets

Download only the dataset required by your run (for example, `eurosat-spatial` for the first run below, stored under `data/eurosat/`):

```bash
geo-eval-harness download eurosat-spatial
```

For other benchmarks, fetch individual datasets by name (for example `geo-eval-harness download resisc45` or `geo-eval-harness download burn_scars pastis flair2`). Optional bulk downloads such as `geo-eval-harness download geobench_v2` fetch every benchmark V2 dataset into `data/geobenchv2/<name>`, so add `--datasets flair2` if you only need one V2 dataset.

Note that `eurosat-spatial` (torchgeo EuroSAT under `data/eurosat/`) and `m-eurosat` (GeoBench V1 under `data/classification_v1.0_wds/`, downloaded with `geo-eval-harness download m-eurosat` or `geo-eval-harness download geobench_v1 --datasets m-eurosat`) are distinct datasets. Therefore, check the command or YAML file you plan to run and download the dataset it names.

### Running the Benchmark

In a repository checkout, default outputs append to tracked reference CSVs under `results/models/<model name>.csv` and `results/compute_cost.csv`. Therefore, pass a scratch `--output-dir` (such as `outputs/quickstart`) for local and exploratory runs so tracked files stay untouched. Prefix commands with `uv run` if you installed with `uv sync` and have not activated `.venv`.

Assuming `eurosat-spatial` is already downloaded above, validate the configuration without loading weights or data and run RCF (which requires no pretrained weights):

```bash
geo-eval-harness run --model rcf --dataset eurosat-spatial --batch-size 8 --output-dir outputs/quickstart --dry-run
geo-eval-harness run --model rcf --dataset eurosat-spatial --batch-size 8 --output-dir outputs/quickstart
```

After this run completes, inspect `outputs/quickstart/models/rcf.csv`. For `eurosat-spatial`, the `knn5` and `linear` rows report `metric_name: accuracy`, where `metric_value` is the fraction of test images classified correctly and `ci_lower`/`ci_upper` give the 95% bootstrap confidence bounds. See [Results format](docs/user/results-format.rst) for the full schema.

Optional follow-up commands on `eurosat-spatial`:

```bash
# Resume an interrupted run into the same scratch directory (skips completed matching rows)
geo-eval-harness run --model rcf --dataset eurosat-spatial --batch-size 8 --output-dir outputs/quickstart --resume

# Run from the checkout example YAML (timm/resnet50 on eurosat-spatial; writes outputs/quickstart/models/resnet50.csv)
geo-eval-harness run --config docs/examples/image-run.yaml --output-dir outputs/quickstart --dry-run
geo-eval-harness run --config docs/examples/image-run.yaml --output-dir outputs/quickstart --resume

# Run only KNN (with minimal bootstrap) or only linear probing
geo-eval-harness run --model rcf --dataset eurosat-spatial --batch-size 8 --methods knn --bootstrap-samples 100 --output-dir outputs/quickstart
geo-eval-harness run --model rcf --dataset eurosat-spatial --batch-size 8 --methods linear --output-dir outputs/quickstart
```

Filenames under `models/` use each preset's YAML `name` field rather than its selector path, so `timm/resnet50` writes `outputs/quickstart/models/resnet50.csv`. To target a specific GPU on a multi-GPU machine, pass `--device cuda:1`.

Optional V2 segmentation run (download all three datasets first):

```bash
geo-eval-harness download burn_scars pastis flair2
geo-eval-harness run --model timm/resnet50 --dataset burn_scars --dataset pastis --dataset flair2 --output-dir outputs/seg-smoke
```

Optional compute-cost and batch-profiling commands:

```bash
# Measure per-sample compute cost (GFLOPs, params, throughput) -> outputs/quickstart/compute_cost.csv
geo-eval-harness flops --model timm/resnet50 --output-dir outputs/quickstart

# Measure a fixed real batch -> JSON stdout (or profile.json under --output-dir)
geo-eval-harness profile --model rcf --dataset eurosat-spatial --device cpu
```

## Configuration Architecture

- The installed CLI, `python -m geo_eval_harness`, and `python -m geo_eval_harness.cli` dispatch the same commands. Do not reintroduce a legacy override parser or a second configuration engine.
- `config/` groups Python configuration code; `conf/` contains packaged YAML. `config/run.py` defines `RunConfig` and `load_run_config`; `config/schema.py` holds shared configuration sections and safe YAML loading. Unknown fields, duplicate YAML keys, and wrong types are errors. Profile and FLOPs have their own typed schemas (`config/profile.py` and `config/flops.py`).
- `run`, `profile`, and `flops` declare CLI flags in `commands/<name>_arguments.py`, while `download`, `models`, and `datasets` declare their small argument sets in `cli.py`. Command entry points are lazily exposed via `commands/__init__.py` and dispatch to `commands/_<name>.py` with execution in `commands/_<name>_runtime.py` (`run`, `download`, `profile`, `flops`).
- A run selects a packaged preset with `model: {name: rcf}` (or `timm/resnet50`, matching the relative path under `conf/model/` without `.yaml`), or a custom class with `model: {name: my-model, target: my_package.MyModel, kwargs: {...}}`. Setting `model.target` bypasses packaged preset defaults even if `model.name` matches a catalog preset. Presets in `conf/model/` are validated by `ModelPreset` in `config/presets.py` and support `name`, `target`, `flops_band_config`, `seed_from_run`, `supports_model_normalization`, `supported_datasets`, `mlm`, `kwargs`, `input`, `classification`, `segmentation`, and `dataset_overrides`. The preset's `name` field sets the CSV label and default `results/models/<name>.csv` filename (which can differ from the selector path, as with `timm/resnet50` -> `resnet50`). Metadata is never a constructor kwarg.
- Preserve precedence: built-in defaults < model preset < preset's dataset defaults < explicit YAML < explicit flags. Use unset-aware serialization; explicit `false`, `null`, and `[]` must not be replaced by defaults.
- `resolve_run_config` resolves effective settings per dataset. `build_model` receives runtime `BandSpec` objects and empirical-RCF datasets explicitly; never serialize them into YAML. Existing timm/RCF model dataclasses remain construction boundaries, not a competing configuration system.
- Optional model dependencies stay lazy. Catalogs, schemas, and dry runs must not load weights or dataset samples.

## Results Layout & Resume

- Each model writes to its own `results/models/<model name>.csv` (not one shared file), so re-running one model only touches that file. Rows are appended, never rewritten in place.
- `--resume` skips a `(dataset, method, bands, normalization, ...)` combo only if an existing row's `config_hash` matches the current run's config. Changing a hashed config field invalidates the match. Classification hashes do not cover the `segmentation` section. Additive `profile` and `intrinsic_dim` settings do not invalidate equivalent classification results; their own metric completeness is checked separately.
- `config_hash` hashes configuration values only; it does not inspect wrapper code changes or checkpoint file contents at the same path. After editing model code or replacing a checkpoint file, write to a new `--output-dir` or pass `--no-resume`.
- `run` skips `profile` and `intrinsic_dim` for segmentation datasets. For classification, profiles use a training batch from each dataset, and intrinsic-dimension and feature-spectrum estimates use each selected split. Use a fresh `--output-dir` or `--no-resume` after changing profile timing or `intrinsic_dim.max_samples`; those settings are not hashed. Few-shot episodes go to `results/few_shot/<model name>.csv`, keyed additionally by `shots` and `episode_seed`.
- `--output-dir` / `output.directory` sets one root for all command outputs. Image runs use `models/`, `profiles/`, `intrinsic_dim/`, and `few_shot/` beneath it; `flops` uses `compute_cost.csv`. `--output` / `output.file` overrides the root and combines image-run measurements in one CSV, except that `--output-dir` without `--output` overrides a YAML `output.file`. Standalone `profile` defaults to JSON stdout, or writes `profile.json` under an explicit root.
- Don't hand-edit `config_hash`/`KEY_COLS` logic without checking `resume.py`'s docstring first; it's easy to silently invalidate every existing row across `results/models/`.

## Datasets

All datasets are loaded from `./data/<canonical-subdir>` relative to the current working directory (no env vars, no overrides). GeoBench V1 datasets use the `m-` prefix (for example `m-eurosat` under `data/classification_v1.0_wds/`), while GeoBench V2 datasets (under `data/geobenchv2/`) and standalone torchgeo / Hugging Face datasets (such as `eurosat-spatial` under `data/eurosat/`) use no `m-` prefix.

Do not rely on a copied list here. Query the live catalog with `geo-eval-harness datasets` (or `geo-eval-harness datasets <name>` for task metadata), inspect `_REGISTRY_SPEC` in [loading.py](src/geo_eval_harness/datasets/loading.py) for the authoritative registry and download targets, and see [Datasets](docs/user/datasets.rst) for splits, bands, and licenses.

## Code Style Guidelines

### Python Version and Type Hints

- **Python 3.12+** (targeting 3.12)
- Use modern type hints: `list[str]`, `dict[str, Any]`, `X | None`
- Do NOT use deprecated typing imports: `List`, `Dict`, `Optional`, `Union`
- Do NOT use `from __future__ import annotations`; use `Self`, quoted annotations, or explicit imports for forward references

### Import Ordering

```python
import logging  # 1. Standard library
from dataclasses import dataclass

import numpy as np  # 2. Third-party
import torch

from geo_eval_harness.datasets import get_datasets  # 3. Local imports

logger = logging.getLogger(__name__)
```

### Naming Conventions

| Type | Convention | Example |
|------|------------|---------|
| Variables/functions | `snake_case` | `get_datasets`, `embed_split` |
| Classes | `PascalCase` | `BenchDataset`, `BenchModel` |
| Constants | `SCREAMING_SNAKE_CASE` | `NUM_CLASSES_PER_DATASET` |
| Private methods | `_leading_underscore` | `_load_sample_metadata` |

### Module Constants

Declare module-level constants at the top of the file, below the imports and before the first function or class. A constant may follow a definition only when its value uses a later function or class, such as a registry of the classes above it.

### Type Annotations

Always annotate function signatures:

```python
def get_datasets(
    dataset_name: str = "m-forestnet",
    partition_name: str = "default",
    batch_size: int = 32,
    *,
    return_val: bool = False,
    num_workers: int = 8,
    image_size: int | None = None,
    interpolation: str = "bilinear",
    bands: str | Iterable[str] | None = "rgb",
    time_steps: int | None = None,
    shuffle_train: bool = True,
) -> tuple[Any, ...]: ...
```

### Documentation Style (Google-style)

```python
def _forward_patch_features(
    self,
    images: torch.Tensor,
) -> torch.Tensor:
    """Return a batch of vector embeddings (B, K).

    Args:
        images: Normalized input images, shape (B, C, H, W).

    Returns:
        Embeddings tensor of shape (B, K).
    """
```

### Error Handling and Logging

Use explicit exceptions with descriptive messages. Use `logging`, NOT `print()`:

```python
logger = logging.getLogger(__name__)
logger.info("Processing dataset: %s", dataset_name)

if not self.dataset_dir.exists():
    raise FileNotFoundError(f"Dataset directory not found: {self.dataset_dir}")
```

### No defensive imports or bare-`Exception` catches

**Do NOT write fallback `try`/`except ImportError` blocks for hard dependencies.** Every package listed under `[project.dependencies]` in `pyproject.toml` is guaranteed to be installed; pretending otherwise just papers over real breakage and forces every reader to mentally evaluate the fallback path.

```python
# ❌ BAD: hides the real failure mode behind a fake fallback
try:
    from torchgeo.datasets import DatasetNotFoundError
except ImportError:  # pragma: no cover - older torchgeo versions
    DatasetNotFoundError = FileNotFoundError

# ✅ GOOD: torchgeo is a hard dep, just import it
from torchgeo.datasets import DatasetNotFoundError
```

The same rule applies to bare `except Exception:` blocks that swallow errors to "keep going". If you want to skip a single iteration in a sweep, catch the *specific* exception you expect (e.g. `FileNotFoundError`, `DatasetNotFoundError`, `pandas.errors.ParserError`). Letting unexpected failures propagate is a feature, not a bug.

### Class Patterns

```python
@dataclass
class BandStats:
    mean: list[float]
    std: list[float]


class BenchModel(nn.Module, ABC):
    @abstractmethod
    def _forward_patch_features(self, images: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError
```

Implement `_forward_patch_features`, not the public `forward_patch_features`: the public method applies the configured normalization before calling the hook.

## Ruff Configuration

`pyproject.toml` is authoritative; check it before assuming a rule is off.

- **Line length:** 100 characters. `E501` is ignored because `ruff format` handles wrapping, and `W505` caps docstring and comment length at 100.
- **Target:** Python 3.12
- **Enabled rules:** `A, ANN, ARG, B, BLE001, C4, C901, D, E, ERA, F, FBT001, FBT002, FURB, G, I, LOG, NPY, PERF, PGH003, PGH004, PIE, PLR0911, PLR0912, PLR0913, PLR0915, PLR5501, PT, RET505, RET506, RET507, RET508, RUF, S110, SIM, T201, TID251, TRY, UP, W, W505`
- **Ignored:** `ANN401, B008, D104, D105, D107, E501, SIM108, SIM116, TRY003`
- **Docstrings:** `D` (pydocstyle) is enabled with `convention = "google"`, so the docstring style below is enforced, not merely encouraged.
- **Per-file ignores:** `tests/**` drops `ANN`, `ARG`, and `D`; `experiments/cleanlab/**` drops `D`; `cli.py`, `commands/**`, and `scripts/check_dead_code.py` drop `T201` because CLI and gate payloads go to stdout.
- **Banned imports (`TID251`):** `from __future__ import annotations` and `contextlib.suppress`.
- **Complexity caps:** max-complexity 10, max-args 5, max-branches 12, max-returns 6, max-statements 50.

## Testing Patterns

Every test should catch a regression the existing suite would miss. Before adding one, name that regression and check whether an existing test or parametrization already covers it; if so, add a case there instead of a new test. Prefer one representative case over a large parameter grid when the extra cases exercise the same code path. Don't add tests that pin superseded behavior, such as old hash values, retired formats, or proof that legacy rows are rejected. When a change makes an existing assertion obsolete, update or delete it rather than rewriting it to check the old behavior a different way.

```python
@pytest.mark.slow
@pytest.mark.parametrize("dataset_name", ["eurosat-spatial", "flair2"])
def test_rgb_sample(dataset_name):
    require_dataset_data(dataset_name)
    bench = get_bench_dataset_class(dataset_name)()
    sample = bench.get_dataset("train", bands=tuple(bench.rgb_bands))[0]
    assert sample["image"].shape[0] == len(bench.rgb_bands)
```

## Key Dependencies

Core runtime dependencies and their version bounds live in `[project.dependencies]` in [pyproject.toml](pyproject.toml) (and locked versions in `uv.lock`). Optional extras live under `[project.optional-dependencies]` (`dev`, `docs`, `lora`, `mlm`, `olmoearth`, plus `all`). TerraTorch requires the separate source installation in [Installation](docs/user/installation.rst). Optional model wrappers import their dependencies lazily inside methods or `__init__`; do not add top-level imports for optional extras at module scope.

## Common Gotchas

1. **Data lives at `data/`**: Always `data/<canonical-subdir>/` from CWD. No env vars, no overrides. V1 uses the pinned `calebrob6/geobenchv1-webdataset` JSON mirror with archive SHA-256 checks. Pickle metadata is not supported.
2. **No documentation for refactoring**: Don't create docs for internal refactors.
3. **Offline vs. downloaded tests**: Default `pytest` runs unit, offline `integration`, and `geography` tests without downloaded datasets or pretrained weights. Only `-m slow` and `-m accuracy_check` require downloaded data or weights (and optional slow real-data tests skip when their dataset directory under `data/` is absent).
4. **Model reinitialization**: Models are reinitialized per-dataset to handle varying input channels.
5. **V1 vs V2 datasets**: V1 uses `m-` prefix, V2 uses no prefix.
