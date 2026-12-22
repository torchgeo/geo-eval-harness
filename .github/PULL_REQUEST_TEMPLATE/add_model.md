## Add model: <!-- model name here -->

Use this template for PRs that add a new model and contribute its benchmark
rows to `results/models/<model name>.csv`.

Docs:

- [Run your own model with the harness](https://torchgeo.org/geo-eval-harness/user/eval_own_model.html)
- [Datasets](https://torchgeo.org/geo-eval-harness/user/datasets.html)
- [Results format](https://torchgeo.org/geo-eval-harness/user/results-format.html)

### 1. Model summary

| Field | Value |
|-------|-------|
| **Model name** | <!-- e.g. `new_model` as it appears in the results CSV --> |
| **Class** | <!-- e.g. `geo_eval_harness.models.NewModel` --> |
| **Model preset** | <!-- e.g. `src/geo_eval_harness/conf/model/new_model.yaml` --> |
| **Pretraining data** | <!-- e.g. Sentinel-2 global, fMoW, ImageNet, etc. --> |
| **Sensor coverage** | <!-- e.g. Sentinel-2 RGB, Sentinel-2 multispectral, aerial RGB --> |
| **Weights URL** | <!-- Hugging Face Hub repo, release asset, or equivalent public URL --> |
| **Weights license** | <!-- License for the checkpoint --> |
| **Checkpoint SHA-256** | <!-- File digest --> |
| **Hugging Face revision** | <!-- Full commit hash, or N/A for other hosts --> |
| **Paper / project page** | <!-- URL if available, otherwise N/A --> |
| **Required extra** | <!-- e.g. `newmodel`, or N/A if no new extra is needed --> |

### 2. Add the model

Follow [Add your model to the catalog](https://torchgeo.org/geo-eval-harness/user/eval_own_model.html#add-your-model-to-the-catalog).

- [ ] Class inherits `BenchModel` and implements `_forward_patch_features(images) -> (B, K)`.
- [ ] Class is exported from `src/geo_eval_harness/models/__init__.py` and listed in `__all__`.
- [ ] Model preset exists at `src/geo_eval_harness/conf/model/<name>.yaml` with the correct `target`, result `name`, and constructor `kwargs`.
- [ ] Model preset includes STAC MLM metadata under `mlm:` (`architecture`, `description`, `output_size`, `pretrained`, and provenance).
- [ ] The wrapper honors input BandSpecs and either supports selectable normalization or documents and reports its fixed preprocessing via `fixed_normalization`.
- [ ] Model weights are publicly accessible without authentication.
- [ ] Optional dependencies are declared under `[project.optional-dependencies]` in `pyproject.toml`, if needed.
- [ ] Tests cover all added code in `tests/test_<model>.py`.
- [ ] Fast tests use random tensors and no network I/O.
- [ ] A `@pytest.mark.slow` test verifies the checkpoint and matches embeddings from the authors' implementation on a fixed input.

### 3. Run the model on every compatible dataset

Follow [Submit results](https://torchgeo.org/geo-eval-harness/user/eval_own_model.html#submit-results). List the datasets evaluated and paste the commands needed to download them. The example below covers only two datasets.

```bash
uv run geo-eval-harness download eurosat-spatial resisc45
```

Paste the exact commands used to produce the submitted rows. If you ran with `--config`, include the full YAML below or link to the file in this branch, selecting the packaged preset by name without `model.target`; if you used CLI flags only, delete the YAML block.

```yaml
model:
  name: <model_config_name>
datasets: [eurosat-spatial, resisc45]  # Replace with every applicable dataset (add segmentation datasets such as flair2 if supported).
input:
  bands: rgb
  normalization: dataset
runtime:
  device: cuda:0
```

Replace the example commands below with the CLI-flag or `--config` commands you ran, adding `--resume` if you continued an interrupted sweep:

```bash
uv run geo-eval-harness run --config new_model_run.yaml --dry-run
uv run geo-eval-harness run --config new_model_run.yaml --resume
```

If a dataset cannot run because the model does not support that sensor or
modality, list it here with the exact error or reason. Otherwise write `None`.

| Skipped dataset | Reason |
|-----------------|--------|
| <!-- e.g. kuro_siwo --> | <!-- e.g. Model needs color images; this dataset provides radar and elevation. --> |

### 4. Commit results

The goal is for maintainers to review and merge the model code and its
benchmark rows together. Each model writes to its own
`results/models/<model name>.csv`, so your PR should add exactly one new
results file and leave every other model's file untouched.

- [ ] New rows are committed to `results/models/<model name>.csv`.
- [ ] Added result rows are only for this model and the commands reported above.
- [ ] No other model's results file was added, edited, or removed.
- [ ] Result rows match the documented [CSV schema](https://torchgeo.org/geo-eval-harness/user/results-format.html).
- [ ] Added row count: <!-- e.g. 42 rows -->

### 5. Reproduction details

Paste the exact install command for this branch, including any required extra alongside `dev` (e.g. `uv sync --extra dev --extra newmodel`).

```bash
uv sync --extra dev
```

After installing, run the download commands in section 3. Then rerun each submitted command with the same model, datasets, and evaluation flags, substituting `--output-dir outputs/reproduction` for any `--output` or `--output-dir` flags and `--no-resume` for `--resume` so the run neither skips completed evaluations nor appends to the submitted CSV. If the submission uses a YAML config, save it as `new_model_run.yaml` (or use its path in the checkout) and run the command below:

```bash
uv run geo-eval-harness run --config new_model_run.yaml --output-dir outputs/reproduction --no-resume
```

Hardware and software used for submitted results:

| Field | Value |
|-------|-------|
| **Commit SHA** | <!-- `git rev-parse HEAD` --> |
| **OS** | <!-- e.g. Ubuntu 24.04 --> |
| **CPU/GPU** | <!-- e.g. A100 80GB, M3 Max, CPU-only --> |
| **Python** | <!-- `python --version` --> |
| **geo-eval-harness command** | <!-- paste the exact command used --> |

### 6. Local checks

- [ ] `uv run pytest --no-cov tests/test_<model>.py` passes locally.
- [ ] `uv run pytest --no-cov -m slow tests/test_<model>.py` passes locally, if pretrained weights were added.
- [ ] `uv run pytest --no-cov` passes locally.
- [ ] `uv run ruff check . && uv run ruff format --check .` passes locally.
