Run your own model with the harness
===================================

Wrap your PyTorch model in ``BenchModel`` to benchmark it locally. If you only need results for your own experiments or publication, stop after :ref:`eval-results`. To list the model in the shared catalog, contribute the wrapper and benchmark rows and link to publicly downloadable weights as described in :ref:`add-your-model-to-the-catalog`.

.. _eval-prerequisites:

Prerequisites
-------------

For a private evaluation, :doc:`install the harness <installation>` in the same Python environment as your model wrapper. The examples below prefix commands with ``uv run`` for a source checkout; if you installed the harness with ``pip`` into an active environment, omit ``uv run`` (do not mix conda activation with ``uv sync``).

If your wrapper is already importable, download the RGB example dataset ``eurosat-spatial`` with ``geo-eval-harness download eurosat-spatial`` (or another compatible dataset from :doc:`datasets`) and jump directly to :ref:`eval-model-config`. Otherwise, clone the repository so you can copy the starter template:

.. code-block:: console

   $ git clone https://github.com/torchgeo/geo-eval-harness.git
   $ cd geo-eval-harness
   $ uv sync --extra dev

Only if your wrapper depends on an optional extra already declared in :file:`pyproject.toml` (for example ``olmoearth``), include it in the same sync command:

.. code-block:: console

   $ uv sync --extra dev --extra olmoearth

Download ``eurosat-spatial`` for the example below, or choose another compatible dataset from :doc:`datasets`:

.. code-block:: console

   $ uv run geo-eval-harness download eurosat-spatial

.. _eval-implement:

Implement your model
--------------------

Copy the starter template into your working directory and fill in its ``TODO`` sections:

.. code-block:: console

   $ cp src/geo_eval_harness/models/contrib_template.py ./new_model.py

The template defines ``NewModel``, whose constructor receives the selected ``bands`` and ``normalization`` strategy. Pass both through to ``super().__init__``, and implement ``_forward_patch_features`` without overriding ``forward_patch_features`` so ``BenchModel`` calls ``normalize_inputs`` once before your backbone runs.

.. _eval-normalization:

Implementing normalization
^^^^^^^^^^^^^^^^^^^^^^^^^^

See :ref:`input-normalization` for the five CLI and YAML normalization choices (``dataset``, ``model``, ``minmax``, ``minmax_zscore``, and ``none``) and their exact formulas. Pick the wrapper pattern that matches how your model handles pixel scales:

* **Standard selectable normalization (most wrappers):** forward ``normalization`` unchanged to ``super().__init__``. This gives your model ``dataset``, ``minmax``, ``minmax_zscore``, and ``none`` automatically.
* **Shared model-native conversion:** if your backbone uses standard per-channel ``(x - mean) / std`` after scaling for ``InputUnit.S2_DN``, ``InputUnit.REFLECTANCE_0_1``, or ``InputUnit.UINT8``, declare ``expected_input_unit``, ``pretrain_mean``, and ``pretrain_std`` on the class for ``--normalization model``. For ``UINT8``, supply statistics for byte inputs divided by 255. For both ``UINT8`` and ``REFLECTANCE_0_1`` targets, ``to_reflectance`` divides Sentinel-2 digital numbers (DN) by 10,000 without clipping. For Landsat Collection 2 Level-2 inputs, it computes ``DN * 0.0000275 - 0.2`` and sets negative values to zero. Neither conversion caps values at 1. The shared builder does not convert to ``S2_TCI`` or back to ``LANDSAT_C2_L2_DN``; for those scales, SAR dB conversion, or other custom formulas, implement a custom normalizer in the wrapper.
* **Custom normalizer only for model-native runs:** if your wrapper supports selectable modes like ``dataset`` and ``none`` alongside a custom ``model_native`` pipeline, set ``self.handles_own_normalization = (normalization == NormalizationStrategy.MODEL_NATIVE)`` before ``super().__init__`` and build your own ``self._normalizer`` when that flag is ``True`` (see :file:`src/geo_eval_harness/models/smarties.py`). That bypasses the shared normalizer only for ``--normalization model``.
* **Wrapper-owned fixed preprocessing:** if your backbone always normalizes raw inputs internally, set ``handles_own_normalization = True`` on the class so ``BenchModel`` passes raw inputs through to it. This flag skips shared normalization and leaves the actual transform to your backbone. Changing the constructor default to ``"identity"`` does not prevent double normalization because the runner passes ``normalization`` explicitly. Users do not need to set ``--normalization none``.

  Set ``fixed_normalization`` on the class to report the policy in CSV rows and resume lookups, for example ``NormalizationStrategy.MODEL_NATIVE`` in :class:`~geo_eval_harness.models.OlmoEarthBenchModel`. This attribute only controls reporting. The resolved ``input.normalization`` still contributes to ``config_hash``, so changing ``--normalization`` can trigger a rerun even if the backbone receives the same inputs.

See :file:`src/geo_eval_harness/models/_normalization.py` and :file:`src/geo_eval_harness/models/_input_units.py` for the shared helpers.

Accessing band metadata
^^^^^^^^^^^^^^^^^^^^^^^

Because the runner constructs a fresh instance of your class for each dataset, ``bands`` always contains the exact :class:`~geo_eval_harness.datasets.BandSpec` objects selected for that run. Models that need wavelengths, sensor routing, or band names can inspect these fields in ``__init__``:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Field
     - Meaning
   * - ``wavelength_um``
     - Center wavelength in micrometers for optical bands, or ``None`` for radar (SAR) and elevation bands. Used by wavelength-aware encoders such as DOFA.
   * - ``sensor``
     - Sensor family tag such as ``"s2"``, ``"landsat"``, ``"aerial"``, ``"planet"``, or ``"worldview"``. Spellings vary across datasets (radar uses ``"s1"``, ``"s1_asc"``, ``"s1_desc"``, or ``"sar"``; elevation uses ``"dem"`` or ``"elevation"``), so check every tag you support.
   * - ``name``
     - Short band name such as ``"red"``, ``"nir"``, ``"vv"``, or ``"b02"``. Naming follows each dataset (Sentinel-2 blue is ``"blue"`` in ``eurosat-spatial`` and ``"b02"`` in ``benv2``).

Store whatever metadata your forward pass needs in ``__init__``:

.. code-block:: python

   import torch

   from geo_eval_harness.datasets.base import BandSpec
   from geo_eval_harness.models.interface import BenchModel

   class NewModel(BenchModel):
       def __init__(
           self,
           bands: list[BandSpec],
           *,
           pretrained: bool = True,
           normalization: str = "bandspec_zscore",
           **kwargs: object,
       ) -> None:
           super().__init__(bands=bands, normalization=normalization, **kwargs)

           # Each model instance receives the bands selected for its dataset.
           self.wavelengths = [b.wavelength_um for b in bands]  # None where the dataset declares no wavelength.
           self.sensors = [b.sensor for b in bands]             # e.g. "s2", "landsat"
           self.band_names = [b.name for b in bands]            # e.g. "red", "nir"

           self.backbone = ...  # Load your model here.

       def _forward_patch_features(self, images: torch.Tensor) -> torch.Tensor:
           return self.backbone(images, wavelengths=self.wavelengths)

For a working example, see ``TorchGeoDOFABench`` in :file:`src/geo_eval_harness/models/torchgeo_models.py`.

Segmentation layers and acquisition dates
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Classification needs a pooled ``(B, K)`` embedding from ``_forward_patch_features``. For segmentation, select intermediate feature maps with ``segmentation.layers`` and a compatible head. Follow :doc:`segmentation-layers` to identify the module names, order the layers, and declare the feature layout. For example presets, see :file:`src/geo_eval_harness/conf/model/timm/resnet18.yaml` and :file:`src/geo_eval_harness/conf/model/mmearth/convnextv2_atto.yaml`.

If your model uses capture dates, override ``forward_batch(images, *, doy=None)`` and keep ``_forward_patch_features`` for callers that pass only images. Both runners pass raw images and, when available, the day of year (``doy``, 1 to 366). A segmentation ``mask`` holds the ground-truth labels and must never be used as input.

If your override calls the encoder directly, pass ``self.normalize_inputs(images)`` to it, as :class:`~geo_eval_harness.models.TesseraBenchModel` does. If it calls ``self.forward_patch_features`` instead, pass the raw images: that method already applies the model's normalization.

.. _create-a-model-config:
.. _eval-model-config:

Configure a local run
---------------------

If your wrapper is already installed in your Python environment, you do not need to modify ``PYTHONPATH``. If you copied the template to :file:`./new_model.py` instead, add the current directory to ``PYTHONPATH`` in a POSIX shell so the CLI can import ``new_model.NewModel``:

.. code-block:: console

   $ export PYTHONPATH="$PWD:$PYTHONPATH"

Create :file:`new_model_run.yaml`, pointing ``model.target`` at your class and writing outputs to a scratch folder outside :file:`results/models/`. This example imports ``NewModel`` from :file:`new_model.py`; if your wrapper lives in an installed package, replace ``new_model.NewModel`` with your module import path and list only the constructor arguments your class accepts (for instance, drop ``pretrained: true`` if your wrapper expects a checkpoint path instead):

.. code-block:: yaml

   model:
     name: new_model
     target: new_model.NewModel
     kwargs:
       pretrained: true
   datasets: [eurosat-spatial]
   input:
     normalization: dataset
   runtime:
     device: cpu
   output:
     directory: outputs/new_model_smoke

The runner forwards the entries under ``model.kwargs`` directly to your constructor. Setting ``model.target`` instantiates that class directly and ignores packaged preset defaults, even if ``model.name`` matches a catalog preset. See :doc:`configuration` for how CLI flags, run YAML, and preset defaults interact, run ``geo-eval-harness run --config-help`` for the full schema, or download the :download:`image run example </examples/image-run.yaml>`.

.. note::

   This example defaults to RGB. Select other channels with ``input.bands`` or ``--bands`` and set normalization with ``input.normalization`` or ``--normalization``. Keep both out of ``model.kwargs`` because the runner passes the resolved :class:`~geo_eval_harness.datasets.BandSpec` list and normalization strategy to your constructor.

.. _eval-run:

Run the benchmark
-----------------

Validate the YAML before running the benchmark. A dry run checks configuration fields without importing your wrapper or loading checkpoint weights:

.. code-block:: console

   $ uv run geo-eval-harness run --config new_model_run.yaml --dry-run

Run both classification probes with the same file:

.. code-block:: console

   $ uv run geo-eval-harness run --config new_model_run.yaml

If a run is interrupted before both probes finish, rerun the same command with ``--resume`` to skip measurements already written to disk. Optionally, for a faster smoke run on CPU, skip the linear probe and reduce bootstrap draws with ``--methods knn --bootstrap-samples 10``.

.. _verify-pretrained-weights:

Verify pretrained weights
^^^^^^^^^^^^^^^^^^^^^^^^^

A clean forward pass does not guarantee your pretrained checkpoint was loaded, because it can still succeed with randomly initialized weights. Before trusting any benchmark score, put both your wrapper and the authors' original encoder in ``eval()`` mode with the same checkpoint, preprocessing, and seeded input tensor, then compare an embedding slice with ``torch.testing.assert_close``. Checking only that outputs differ from a fresh random initialization cannot tell you which weights loaded. For a concrete example, see ``test_official_weights_match_upstream_encoder`` in :file:`tests/test_mmearth.py`; you can run this check privately against a local checkpoint without publishing your weights.

.. _eval-results:

Results
-------

With the configuration above, inspect :file:`outputs/new_model_smoke/models/new_model.csv`. On ``eurosat-spatial``, the ``knn5`` and ``linear`` rows report the fraction of test images classified correctly under ``metric_value``. If you passed ``--methods knn``, only the ``knn5`` row is written. See :doc:`quickstart` for a walkthrough of reading result rows and :doc:`results-format` for the full column schema.

Keep ``output.directory`` set while experimenting in a source checkout; without it, results append to :file:`results/models/<model name>.csv`. Whenever you edit wrapper code or overwrite a checkpoint file at the same path, switch to a new output directory or pass ``--no-resume``, because resume keys on configuration values and cannot detect code or weight changes.

If you are evaluating a private model for your own experiments or paper, you can stop here.

.. _add-your-model-to-the-catalog:
.. _contrib-prerequisites:

Add your model to the catalog
-----------------------------

Follow this optional section if you want to contribute your wrapper, public pretrained weights, tests, and benchmark results to the shared catalog in a pull request.

This section assumes you already have a working :file:`new_model.py` and :file:`new_model_run.yaml` inside a development checkout (see :ref:`eval-prerequisites`). If you jumped straight here, complete :ref:`eval-implement` and :ref:`eval-model-config` first. If your wrapper already resides in another package, adjust the module path instead of running the example ``mv`` command verbatim.

Fork the repository on GitHub, add your fork remote, and create a feature branch:

.. code-block:: console

   $ git remote add fork https://github.com/<your-username>/geo-eval-harness.git
   $ git checkout -b add-<model-name>

.. _optional-packaged-model-preset:
.. _contrib-integrate:

Integrate into the package
^^^^^^^^^^^^^^^^^^^^^^^^^^

**1. Move the module** into :file:`src/geo_eval_harness/models/`:

.. code-block:: console

   $ mv new_model.py src/geo_eval_harness/models/new_model.py

**2. Export the class** from :file:`src/geo_eval_harness/models/__init__.py`:

.. code-block:: python

   from .new_model import NewModel

   __all__: list[str] = [
       # Keep the existing entries in alphabetical order.
       "NewModel",
   ]

**3. Add the packaged preset** under :file:`src/geo_eval_harness/conf/model/<selector>.yaml` pointing ``target`` at your package export:

.. code-block:: yaml

   name: new_model
   target: geo_eval_harness.models.NewModel
   kwargs:
     pretrained: true

The CLI ``--model`` selector is the file's path relative to ``conf/model/`` without ``.yaml`` (for example, ``timm/resnet18`` for :file:`conf/model/timm/resnet18.yaml`), whereas the YAML ``name`` field sets the label written to CSV rows and the default file :file:`results/models/<name>.csv`.

Update your local :file:`new_model_run.yaml` to select the packaged preset and **remove** ``model.target`` (because the local file has moved, and even a package-qualified ``target`` bypasses the preset's defaults):

.. code-block:: yaml

   model: {name: new_model}

This selector replaces the entire local ``model`` block while ``datasets``, ``input``, and the scratch ``output.directory`` stay in the run file; keep only intentional run overrides while testing. A preset can also define defaults under ``input``, ``classification``, ``segmentation``, and ``dataset_overrides``, plus optional ``supported_datasets`` or ``supports_model_normalization: false`` to reject incompatible runs before loading data. For spatial encoders, list coarse-to-fine ``segmentation.layers`` in the preset. Include an ``mlm`` section (architecture, description, ``output_size``, ``pretrained``, and provenance) so :doc:`stac-models` can export STAC MLM metadata for the preset.

**4. Declare optional dependencies** in :file:`pyproject.toml` if your model needs packages beyond the core dependencies. Put the dotted ``optional-dependencies.newmodel`` key under the existing ``[project]`` heading, alongside the other extras, and append ``geo-eval-harness[newmodel]`` to the existing ``optional-dependencies.all`` list:

.. code-block:: toml

   optional-dependencies.all = [
     # Keep the existing extras.
     "geo-eval-harness[newmodel]",
   ]
   optional-dependencies.newmodel = [
     "newpackage>=1.0",
   ]

Install the extra from your local checkout and update ``uv.lock``:

.. code-block:: console

   $ uv sync --extra dev --extra newmodel
   $ uv lock

.. note::

   Document any required extra in the constructor docstring and PR description, and import optional packages inside ``__init__`` or your weight loader rather than at module scope so users without that extra can still import ``geo_eval_harness.models``. Do not wrap required dependencies in fallback ``ImportError`` blocks, and never silently fall back to random weights when pretrained loading fails.

**5. Check the packaged preset** from the CLI once any optional extra is installed:

.. code-block:: console

   $ uv run geo-eval-harness models new_model
   $ uv run geo-eval-harness run --model new_model --dataset eurosat-spatial --device cpu \
       --methods knn --bootstrap-samples 10 --output-dir outputs/new_model_smoke

The ``models`` command confirms the harness discovers your preset, while the KNN run imports the packaged wrapper and exercises it end to end on ``eurosat-spatial``. Because a successful smoke run does not verify checkpoint fidelity on its own, confirm your weights match the upstream encoder as described in :ref:`verify-pretrained-weights`.

**6. Document the model** in three files:

* :file:`docs/user/models.rst`: preset names, supported sensors and bands, normalization, and any segmentation or LoRA defaults.
* :file:`docs/api/models.rst`: an ``.. autoclass::`` entry for your wrapper.
* :file:`docs/user/changelog.rst`: a short entry under ``Unreleased``.

.. _weights:
.. _contrib-weights:

Pretrained weights
^^^^^^^^^^^^^^^^^^

New catalog models must download their pretrained weights publicly and automatically so anyone can reproduce your results from a fresh install without logging in or placing files by hand:

* Host weights at a **public URL without authentication**, preferably on `HuggingFace Hub <https://huggingface.co/models>`_. Older wrappers that require a local path (such as :file:`src/geo_eval_harness/models/terrafm.py`) are legacy exceptions, not the pattern for new models.
* Test automatic loading from a clean install of your branch with any required extra, since the published PyPI package will not include your new wrapper or extra.
* For Hugging Face files, call ``geo_eval_harness.hub.fetch_pinned_file`` with a full commit hash and SHA-256 checksum as in :file:`src/geo_eval_harness/models/smarties.py`. For other hosts, verify the SHA-256 checksum before loading.
* Include the checkpoint URL, license, SHA-256 checksum, and (for Hugging Face) the full commit hash in the PR description.

.. _contrib-tests:

Write tests
^^^^^^^^^^^

Create :file:`tests/test_<model>.py` to test your wrapper through its packaged preset, verify exact output shapes, and confirm unsupported inputs raise clear errors.

**Fast tests (run in CI with no network access):** build through ``load_model_preset`` and ``build_model`` with ``pretrained=False`` and real dataset :class:`~geo_eval_harness.datasets.BandSpec` lists rather than invented band counts. Assert the exact embedding width ``(B, K)`` so an unedited ``nn.Identity`` placeholder cannot pass, check rejected inputs (incompatible bands or unsupported normalization modes), and test ``preset.segmentation.layers`` with :class:`~geo_eval_harness.segmentation_probe.SegmentationProbe` if your model supports segmentation.

The runnable example below exercises the packaged ``mmearth/convnextv2_atto`` preset end to end; adapt the preset name, band selection, width ``320``, and error check to your own model (see :file:`tests/test_mmearth.py` for full normalization and checkpoint-hash tests, and :file:`tests/test_run_input_validation.py` for testing ``UnsupportedNormalizationError``):

.. code-block:: python

   import pytest
   import torch

   from geo_eval_harness.bands import BandCompatibilityError
   from geo_eval_harness.config.presets import build_model, load_model_preset
   from geo_eval_harness.config.schema import ModelConfig
   from geo_eval_harness.datasets.eurosat import EuroSATSpatial
   from geo_eval_harness.segmentation_probe import SegmentationProbe


   def test_preset_forward_segmentation_and_rejected_bands() -> None:
       """Build through the packaged preset with random weights and check shapes and errors."""
       preset = load_model_preset(
           ModelConfig(name="mmearth/convnextv2_atto", kwargs={"pretrained": False})
       )
       bench = EuroSATSpatial()

       with pytest.raises(BandCompatibilityError):
           build_model(preset, bands=bench.resolve_band_specs("rgb"))

       bands = bench.resolve_band_specs(preset.input.bands)
       model = build_model(preset, bands=bands, normalization="bandspec_zscore").eval()
       model.probe_input_size = 32

       x = torch.randn(2, len(bands), 32, 32)
       with torch.no_grad():
           out = model.forward_patch_features(x)
           assert out.shape == (2, 320)
           assert torch.isfinite(out).all()

           probe = SegmentationProbe(
               model, preset.segmentation.layers, num_classes=3, head_type="fpn"
           ).eval()
           logits = probe(x)
           assert logits.shape == (2, 3, 32, 32)
           assert torch.isfinite(logits).all()

**Slow weight-download test (run locally before opening the PR):** put the embedding comparison from :ref:`verify-pretrained-weights` inside a ``@pytest.mark.slow`` test that downloads the checkpoint, verifies its SHA-256 checksum, and loads the encoder without key mismatches (see ``test_official_weights_match_upstream_encoder`` in :file:`tests/test_mmearth.py`).

Run both fast and slow tests locally (default ``pytest`` skips ``-m slow``):

.. code-block:: console

   $ uv run pytest --no-cov tests/test_new_model.py
   $ uv run pytest --no-cov -m slow tests/test_new_model.py

.. _contrib-results:

Submit results
^^^^^^^^^^^^^^

Use ``--output-dir outputs/<model_name>_dev`` while testing. For submission, run every compatible dataset in the :doc:`catalog <datasets>`: download the selected datasets first, then remove scratch output overrides from your run YAML and command so final rows go to :file:`results/models/<model_name>.csv`.

The following commands illustrate part of the catalog, starting with standalone classification datasets:

.. code-block:: console

   $ uv run geo-eval-harness run --model new_model --device cuda:0 \
       --dataset eurosat-spatial --dataset resisc45 --dataset ucmerced --dataset aid

For GeoBench V2 classification, this example also passes ``--resume`` to skip completed rows if you restart the sweep:

.. code-block:: console

   $ uv run geo-eval-harness run --model new_model --device cuda:0 \
       --dataset benv2 --dataset treesatai --dataset so2sat --dataset forestnet --resume

Use ``--device cpu`` without a CUDA GPU. For larger sweeps or segmentation, pass the run YAML selecting your packaged preset (without ``model.target``) to ``--config``. Include the exact commands and any run YAML in your PR description, along with the datasets evaluated and reasons for skips. Under :file:`results/models/`, commit only your model's CSV. See :doc:`results-format` for CSV columns.

.. _contrib-lint:

Lint and full test suite
^^^^^^^^^^^^^^^^^^^^^^^^

Run the repository checks and full offline test suite before opening your PR:

.. code-block:: console

   $ uv run pre-commit run --all-files
   $ uv run pytest

Model contribution checklist
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* Check that your ``BenchModel`` wrapper passes ``bands`` and ``normalization`` through and puts its forward pass in ``_forward_patch_features`` (see :ref:`eval-normalization`).
* Confirm your wrapper either honors selectable normalization modes or documents and reports its fixed preprocessing via ``fixed_normalization``, and raises clear errors for unsupported sensors, bands, or modes.
* Test that a clean install of your branch downloads the public checkpoint automatically and matches the authors' implementation on a fixed input.
* Run fast offline tests with ``pretrained=False`` through the packaged preset to check exact embedding width, error paths, and segmentation layers if supported.
* Lock any new optional dependency with ``uv lock`` and import it lazily inside the wrapper.
* Export the class, add its preset YAML with ``mlm`` metadata, and document it in the user guide, API reference, and changelog.
* Run ``pre-commit`` and ``pytest`` until both pass locally.
* Commit only your model's CSV under :file:`results/models/` and provide the :ref:`checkpoint details <contrib-weights>` and :ref:`run details <contrib-results>` in the PR.

.. _contrib-pr:

Open the PR
^^^^^^^^^^^

Open a pull request against ``main`` using the **"Add model"** template at `add_model.md <https://github.com/torchgeo/geo-eval-harness/blob/main/.github/PULL_REQUEST_TEMPLATE/add_model.md>`_ (:file:`.github/PULL_REQUEST_TEMPLATE/add_model.md`), filling in the model summary table, reproduction command, skipped-dataset reasons, and template checkboxes.
