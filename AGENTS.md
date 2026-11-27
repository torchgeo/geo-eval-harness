# AGENTS.md

Guidelines for AI coding agents working in the geo-eval-harness repository.

## Project Overview

**geo-eval-harness** is a Python benchmarking framework for evaluating geospatial foundation models on GeoBench datasets (V1 and V2). It uses PyTorch and strict Pydantic configuration with explicit CLI flags and YAML, and provides KNN-5, linear probing, and segmentation (mIoU) evaluation with bootstrapped confidence intervals. Legacy `key=value` and `+key=value` overrides are rejected.

### Key Features
- **Resume Mode**: Skip already-computed experiments when interrupted/restarted
- **Atomic CSV Writes**: Results appended with file locking for parallel job safety
- **GeoBench V1 & V2**: Classification and segmentation benchmark datasets

### Key Directories

```
src/geo_eval_harness/        # Main source package (importable as geo_eval_harness)
  ├── cli.py               # Unified CLI: run/models/datasets/download/profile/flops/embeddings
  ├── main.py              # Benchmark runner (classification + segmentation)
  ├── config/              # Python schemas, preset resolution, and catalog discovery
  ├── resume.py            # config_hash-based resume/skip logic
  ├── results.py            # EvaluationResult schema + atomic per-model CSV writes
  ├── download.py          # Dataset downloads (all registered GeoBench, torchgeo, and HF datasets)
  ├── hub.py               # Exact-commit Hugging Face downloads verified against checksums/*.sha256
  ├── datasets/            # Per-dataset BenchDataset wrappers + V1/V2 base classes
  ├── embeddings/          # Embedding products (AEF, TESSERA, OlmoEarth) read onto sample footprints, stored collections, PCA, evaluated as models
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

`experiments/` holds runnable benchmark studies and the analysis specific to them, along with the GPU job runners they share (`_runner.py` for the classification studies, `_seg_sweep_common.py` for the segmentation sweeps). A study imports its runner as a plain sibling module (`from _runner import ...`) and is invoked as a file, for example `python experiments/run_main_experiments.py --devices 0 1`.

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

Two supported workflows — pick **one** (they manage *separate* environments):

```bash
# Option A — uv (the README's canonical path). Creates and manages its own .venv and ignores any active conda env. Run tools via `uv run …`:
uv sync --extra dev

# Option B — conda (matches the Makefile). Create the env with `make install`, then install editable:
conda activate geo-eval-harness
pip install -e ".[dev]"
```

> Note: `uv sync` always uses its own `.venv`, so a preceding `conda activate` does **not** change what `uv sync` installs into.

## Build/Lint/Test Commands

### Running Tests

```bash
pytest                                    # Unit + offline toy integrations, with coverage
pytest -m integration                     # Only offline integration tests
pytest tests/test_model_settings.py -v     # Run a single test file
pytest tests/test_model_settings.py::test_model_config_rejects_unknown_fields -v
pytest -k "m-eurosat" -v                  # Run tests matching a pattern
pytest --no-cov                           # Skip coverage for faster iteration
pytest -m slow                            # Only downloaded-data/weight tests
pytest -m accuracy_check                  # Only model accuracy baselines
pytest -m geography                       # Only dataset-geography store checks
```

The default selection excludes `slow` and `accuracy_check`, not `integration` or `geography` (CI runs `geography` in one dedicated job instead of the OS/Python matrix). Offline integration tests run real algorithms on small, disjoint on-disk splits and exercise the canonical CLI entry points without downloading data or weights. All tests live under `tests/`; shared helpers go in `tests/support/`, never another test module.

Pytest-cov measures line and branch coverage, including Python subprocesses. `pytest` displays missing coverage and writes `coverage.xml`; `pytest --cov-report=html` also produces `htmlcov/`. Use `--no-cov` for targeted iteration. Tests all use the regular Ruff profile.

Only optional real-data tests skip for missing datasets. V1 slow tests use the JSON shards under `./data/classification_v1.0_wds`; V2 and EuroSAT use `./data/geobenchv2` and `./data/eurosat`. Present legacy pickle caches must be replaced, not skipped or unpickled.

### Linting and Formatting

```bash
ruff check .           # Check for lint errors
ruff check . --fix     # Auto-fix lint errors
ruff format .          # Format code
uv run pyrefly check   # Type check
pre-commit run -a      # Everything CI runs (what `make lint` invokes)
```

Pre-commit also runs a local `uv-lock` hook, so editing `pyproject.toml` without re-locking fails CI. Run `uv lock` (or `pre-commit run -a`) after any dependency change.

A second local hook, `explicit-except`, rejects any `except` clause that does not carry a `# allow-except: <reason>` comment. This is the mechanism behind the "no bare-`Exception` catches" rule below — when a recovery path is genuinely correct, annotate it, for example `except PackageNotFoundError:  # allow-except: source-only imports before package installation`.

### Downloading Datasets

```bash
geo-eval-harness download geobench_v1                       # GeoBench V1 -> data/classification_v1.0_wds/
geo-eval-harness download geobench_v2                       # all benchmark V2 datasets -> data/geobenchv2/<name>
geo-eval-harness download geobench_v2 --datasets benv2,burn_scars  # subset
geo-eval-harness download eurosat                           # torchgeo EuroSAT -> data/eurosat
geo-eval-harness download resisc45                          # torchgeo RESISC45 -> data/resisc45
```

### Running the Benchmark

```bash
# Basic usage
geo-eval-harness run --model timm/resnet50 --dataset m-eurosat

# Quick eval (skip linear probing, minimal bootstrap)
geo-eval-harness run --model rcf --dataset m-eurosat --methods knn --bootstrap-samples 100

# Linear-only evaluation
geo-eval-harness run --model rcf --dataset m-eurosat --methods linear

# Resume a previously interrupted run (skips completed experiments)
geo-eval-harness run --config docs/examples/image-run.yaml --resume

# Evaluate segmentation datasets (V2)
geo-eval-harness run --model timm/resnet50 --dataset burn_scars --dataset pastis --dataset flair2

# Select specific GPU device
geo-eval-harness run --model rcf --dataset m-eurosat --device cuda:1

# Measure per-sample compute cost (GFLOPs, params, throughput) -> results/compute_cost.csv
geo-eval-harness flops --model timm/resnet50

# Measure a fixed real batch -> JSON stdout
geo-eval-harness profile --model rcf --dataset m-eurosat --device cpu
```

## Configuration Architecture

- The installed CLI, `python -m geo_eval_harness`, and `python -m geo_eval_harness.cli` dispatch the same commands. Do not reintroduce a legacy override parser or a second configuration engine.
- `config/` groups Python configuration code; `conf/` contains packaged YAML. `config/run.py` defines `RunConfig` and `load_run_config`; `config/schema.py` holds shared configuration sections and safe YAML loading. Unknown fields, duplicate YAML keys, and wrong types are errors. Profile and FLOPs have their own typed schemas.
- Benchmark commands declare flags in `commands/<name>_arguments.py` and dispatch directly through `commands.<name>` from `cli.py`. The run handler is `commands/_run.py`, with execution in `commands/_run_runtime.py`.
- A run selects `model: {name: rcf}` or a custom `model: {name: my-model, target: my_package.MyModel, kwargs: {...}}`. Presets in `conf/model/` use `name`, `target`, `seed_from_run`, `precomputed` (stored embedding products), `kwargs`, `input`, `classification`, `segmentation`, and `dataset_overrides`. Metadata is never a constructor kwarg.
- Preserve precedence: built-in defaults < model preset < preset's dataset defaults < explicit YAML < explicit flags. Use unset-aware serialization; explicit `false`, `null`, and `[]` must not be replaced by defaults.
- `resolve_run_config` resolves effective settings per dataset. `build_model` receives runtime `BandSpec` objects and empirical-RCF datasets explicitly; never serialize them into YAML. Existing timm/RCF model dataclasses remain construction boundaries, not a competing configuration system.
- Optional model dependencies stay lazy. Catalogs, schemas, and dry runs must not load weights or dataset samples.

## Results Layout & Resume

- Each model writes to its own `results/models/<model name>.csv` (not one shared file), so re-running one model only touches that file. Rows are appended, never rewritten in place.
- `--resume` skips a (dataset, method, bands, normalization, ...) combo only if an existing row's `config_hash` matches the current run's config. Changing a hashed config field invalidates the match. Classification hashes do not cover the `segmentation` section. Additive `profile` and `intrinsic_dim` settings do not invalidate equivalent classification results; their own metric completeness is checked separately.
- One-time, hardware-dependent measurements (`geo-eval-harness flops`, intrinsic-dimension probes) live in their own side files — `results/compute_cost.csv`, `results/profiles/<model name>.csv`, and `results/intrinsic_dim/<model name>.csv` — so a routine metrics rerun doesn't touch them. Few-shot episodes go to `results/few_shot/<model name>.csv`, keyed additionally by `shots` and `episode_seed`.
- `--output-dir` / `output.directory` sets one root for all command outputs. Image runs use `models/`, `profiles/`, `intrinsic_dim/`, and `few_shot/` beneath it; `flops` uses `compute_cost.csv`. `--output` / `output.file` overrides the root and combines image-run measurements in one CSV, except that `--output-dir` without `--output` overrides a YAML `output.file`. Standalone `profile` defaults to JSON stdout, or writes `profile.json` under an explicit root.
- Don't hand-edit `config_hash`/`KEY_COLS` logic without checking `resume.py`'s docstring first; it's easy to silently invalidate every existing row across `results/models/`.

## Datasets

All datasets are loaded from `./data/<canonical-subdir>` relative to the current working directory (no env vars, no overrides — keep it simple).

### GeoBench V1 (Classification) - use `m-` prefix
`m-eurosat`, `m-forestnet`, `m-so2sat`, `m-pv4ger`, `m-brick-kiln`, `m-bigearthnet`

### GeoBench V2 (Classification)
`benv2`, `treesatai`, `so2sat`, `forestnet`

### GeoBench V2 (Segmentation)
`burn_scars`, `caffe`, `cloudsen12`, `dynamic_earthnet`, `flair2`, `fotw`, `kuro_siwo`, `pastis`, `spacenet2`, `spacenet7`

### Standalone classification (torchgeo / Hugging Face)
`eurosat`, `eurosat-spatial`, `eurosat-sar`, `eurosat-sar-spatial`, `resisc45`, `ucmerced`, `aid`, `infrabench-cls`, `eurosat-l`, `eurosat-l-spatial`, `bigearthnet-l`, `lc100-l`

### Standalone segmentation (torchgeo / Hugging Face)
`hotosm_buildings`, `openearthmap-sar`, `open_cities`, `loveda`, `levir-cd-post`, `sen1floods11-s1`, `sen1floods11-s2`, `bright-post-sar`, `bright-post-sar-rgb`, `oscd-post`, `planteur`, `planteur_loio_guadeloupe`, `planteur_loio_martinique`, `planteur_loio_guyane`, `planteur_loio_reunion`, `planteur_loio_mayotte`

**Note:** V1 datasets use the `m-` prefix (e.g., `m-eurosat`), V2 datasets use no prefix. `geo-eval-harness datasets` prints the registry, which is the authoritative list.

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
) -> tuple: ...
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
- **Enabled rules:** `A, ARG, B, BLE001, C4, C901, D, E, ERA, F, FBT001, FBT002, FURB, G, I, LOG, NPY, PERF, PGH004, PIE, PLR0911, PLR0912, PLR0913, PLR0915, PLR5501, PT, RET505, RET506, RET507, RET508, RUF, S110, SIM, T201, TID251, TRY, UP, W, W505`
- **Ignored:** `B008, D104, D105, D107, E501, SIM108, SIM116, TRY003`
- **Docstrings:** `D` (pydocstyle) is enabled with `convention = "google"`, so the docstring style below is enforced, not merely encouraged.
- **Per-file ignores:** `tests/**` drops `ARG` and `D`; `experiments/cleanlab/**` drops `D`; `cli.py`, `commands/**`, and `scripts/check_dead_code.py` drop `T201` because CLI and gate payloads go to stdout.
- **Banned imports (`TID251`):** `from __future__ import annotations` and `contextlib.suppress`.
- **Complexity caps:** max-complexity 10, max-args 5, max-branches 12, max-returns 6, max-statements 50.

## Testing Patterns

Every test should catch a regression the existing suite would miss. Before adding one, name that regression and check whether an existing test or parametrization already covers it; if so, add a case there instead of a new test. Prefer one representative case over a large parameter grid when the extra cases exercise the same code path. Don't add tests that pin superseded behavior, such as old hash values, retired formats, or proof that legacy rows are rejected. When a change makes an existing assertion obsolete, update or delete it rather than rewriting it to check the old behavior a different way.

```python
class TestGeoBenchDatasetBasics:
    def test_dataset_initialization(self, geobench_root):
        bench = get_bench_dataset_class("m-eurosat")()
        dataset = bench.get_dataset("train", bands=tuple(bench.rgb_bands))
        assert len(dataset) > 0

    @pytest.mark.parametrize("dataset_name", ["m-eurosat", "m-forestnet"])
    def test_dataset_loads(self, geobench_root, dataset_name):
        bench = get_bench_dataset_class(dataset_name)()
        dataset = bench.get_dataset("train", bands=tuple(bench.rgb_bands))
        assert len(dataset) > 0, f"{dataset_name} has no samples"
```

## Key Dependencies

Core (see `pyproject.toml` for the authoritative list): `einops>=0.8`, `filelock>=3.12`, `geobenchv2>=0.9`, `geopandas>=0.14`, `h5py>=3.8`, `huggingface-hub>=0.20`, `lazy-loader>=0.4`, `numpy>=1.24`, `pandas>=2`, `pillow>=13`, `pyarrow>=14`, `pydantic>=2.10`, `pyyaml>=6.0.1`, `rasterio>=1.3`, `safetensors>=0.4`, `scikit-learn>=1.4.2`, `shapely>=2.0.4`, `timm>=1.0.20`, `torch>=2.6`, `torchgeo>=0.10.1,<0.11`, `torchid>=0.7.0`, `torchmetrics>=1.4`, `torchvision>=0.21`, `tqdm>=4.66`, `transformers[torch]>=5.14` (SAM 3 encoder and the DPT segmentation head).

Optional extras (`pip install 'geo-eval-harness[extra]'`, or `[all]` for every extra): `dev`, `docs`, `embeddings` (TESSERA and OlmoEarth retrieval), `lora`, `olmoearth`. TerraTorch requires the separate source installation in `docs/user/installation.rst`. Optional model wrappers import their dependencies lazily — don't add a top-level import for one at module scope.

## Common Gotchas

1. **Data lives at `data/`**: Always `data/<canonical-subdir>/` from CWD. No env vars, no overrides. V1 uses the pinned `calebrob6/geobenchv1-webdataset` JSON mirror with archive SHA-256 checks. Pickle metadata is not supported.
2. **No documentation for refactoring**: Don't create docs for internal refactors.
3. **Tests need data**: Tests skip if `data/classification_v1.0_wds` / `data/geobenchv2` / `data/eurosat` aren't on disk.
4. **Model reinitialization**: Models are reinitialized per-dataset to handle varying input channels.
5. **V1 vs V2 datasets**: V1 uses `m-` prefix, V2 uses no prefix.
