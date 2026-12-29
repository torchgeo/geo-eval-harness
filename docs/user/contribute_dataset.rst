Add a Dataset
=============

This guide explains how to wrap a new dataset in ``BenchDataset``, wire up its download command, measure its training-split band statistics, record its geographic coverage, and verify it with tests.

Prerequisites
-------------

Clone the repository and install the development environment with uv:

.. code-block:: console

   $ git clone https://github.com/torchgeo/geo-eval-harness.git
   $ cd geo-eval-harness
   $ uv sync --extra dev

The examples use ``uv run`` to run Python tools in the checkout's ``.venv``. If you installed the project with pip in an activated environment, omit that prefix (see :doc:`installation`).

Before loading any existing dataset, download it with ``geo-eval-harness download``, which accepts one or more dataset names across families as well as ``--datasets`` for GeoBench collection aliases:

.. code-block:: console

   $ uv run geo-eval-harness download flair2
   $ uv run geo-eval-harness download eurosat-spatial flair2
   $ uv run geo-eval-harness download geobench_v2 --datasets flair2

If your new dataset does not belong to an existing family, you will add its download target in `Register and wire up the download`_ below.

Implement BenchDataset
----------------------

For a standalone classification example, compare :file:`src/geo_eval_harness/datasets/resisc45.py` with :file:`tests/test_resisc45.py`. For segmentation, :file:`src/geo_eval_harness/datasets/loveda.py` and :file:`tests/test_loveda.py` show how to remap mask labels and test the ignore value.

Create a new module under :file:`src/geo_eval_harness/datasets/` and subclass :class:`~geo_eval_harness.datasets.base.BenchDataset`:

.. code-block:: python

   from collections.abc import Callable
   from typing import ClassVar

   from torch import Tensor
   from torch.utils.data import Dataset

   from geo_eval_harness.datasets.base import BandSpec, BenchDataset

   class MyDataset(BenchDataset):
       name = "my_dataset"
       data_dir = "my_dataset"        # files live under data/my_dataset
       task = "classification"        # or "segmentation"
       num_classes = 10
       class_names: ClassVar[tuple[str, ...]] = (...)
       bands: ClassVar[list[BandSpec]] = [...]  # Supply measured BandSpecs.
       rgb_bands: ClassVar[list[str]] = ["red", "green", "blue"]
       split_sizes: ClassVar[dict[str, int]] = {"train": 5000, "val": 1000, "test": 2000}

       def get_dataset(
           self,
           split: str,
           *,
           partition: str = "default",
           bands: tuple[str, ...] | None = None,
           transform: Callable[[dict[str, Tensor]], dict[str, Tensor]] | None = None,
       ) -> Dataset[dict[str, Tensor]]:
           raise NotImplementedError("Implement loading and apply the requested bands/transform")

Set ``data_dir`` to the subdirectory under ``data/`` for standalone datasets, ``class_names`` in integer label order for classification datasets, ``rgb_bands`` to the short names loaded by ``--bands rgb``, and ``split_sizes`` to the ``train``/``val``/``test`` counts of your non-overlapping splits. Two optional boolean attributes default to ``False``:

* ``multilabel``: set to ``True`` for multi-label classification datasets such as ``benv2``, ``treesatai``, and ``bigearthnet-l``. Evaluation picks accuracy vs. micro-mAP from whether stacked batch labels are 1-D or 2-D, while the CSV writer picks the metric name from ``multilabel``, so the flag and returned label shape must agree or the CSV will mislabel the score.
* ``supports_partitions``: set to ``True`` only when the wrapper supports reduced training partitions (as V1, HOTOSM, and Open Cities do); otherwise a non-default ``input.partition`` raises an error.

Document the official dataset URL, license and attribution, and split construction in your module docstring. When an upstream release omits a labeled validation or test split, build a deterministic seeded split and commit its membership files, as :file:`src/geo_eval_harness/datasets/loveda.py` does.

What each sample must return
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``get_dataset`` returns a :class:`torch.utils.data.Dataset` whose ``__getitem__`` yields one sample dictionary with raw ``torch.float32`` pixel values, leaving normalization to the model:

* **Single-label classification** (``multilabel = False``): ``"image"`` of shape ``(C, H, W)`` and ``"label"`` as a scalar integer class index in ``0..num_classes - 1`` (for example ``tensor(2)``, stacking to ``(B,)`` in a batch).
* **Multi-label classification** (``multilabel = True``): ``"image"`` of shape ``(C, H, W)`` and ``"label"`` as a 1-D multi-hot vector of length ``num_classes`` (for example ``tensor([1, 0, 1, 0])`` for classes 0 and 2 in a 4-class task, stacking to ``(B, num_classes)`` in a batch).
* **Segmentation**: ``"image"`` of shape ``(C, H, W)`` (or ``(T, C, H, W)`` for multiple frames) and ``"mask"`` as an integer ``(H, W)`` tensor with class IDs ``0..num_classes - 1``. In the wrapper, map nodata or unknown pixels to ``IGNORE_INDEX`` (``255``) from ``geo_eval_harness.datasets.base``. For example, PASTIS uses ``19`` for void pixels, so its wrapper maps ``19`` to ``255`` and keeps class IDs ``0..18``. See :file:`tests/test_loveda.py` for an example checking raw ``float32`` images, remapped ``int64`` masks, and channel order.

Declaring BandSpec metadata
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Each :class:`~geo_eval_harness.datasets.BandSpec` pairs a sensor tag, short ``name``, file-level ``source_name``, train-split statistics, and optical wavelength or physical unit:

.. code-block:: python

   # Optical band: declare center wavelength in micrometers (checked by tests/test_dataset_catalog.py).
   BandSpec("s2", "b04", "B04", mean=0.0, std=1.0, min=0.0, max=1.0, wavelength_um=0.665)

   # Optical USGS Landsat Collection 2 Level-2 SR counts: declare both wavelength_um and unit.
   BandSpec("landsat", "red", "SR_B4", mean=0.0, std=1.0, min=0.0, max=1.0, wavelength_um=0.655, unit="landsat_c2_l2_dn")

   # SAR band: leave wavelength_um as None, and set unit="db" or unit="linear_power" only when confirmed.
   BandSpec("s1", "vv", "VV", mean=0.0, std=1.0, min=0.0, max=1.0, unit="db")

:file:`tests/test_dataset_catalog.py` checks that every optical band declares ``wavelength_um`` in micrometers. Most optical bands leave ``unit=None``, but raw USGS Landsat Collection 2 Level-2 surface reflectance counts must declare **both** ``wavelength_um`` and ``unit="landsat_c2_l2_dn"`` (see :file:`src/geo_eval_harness/datasets/landsatbench.py`) so unit detection applies the USGS scale and offset instead of treating the counts as Sentinel-2 DN. Keep raw counts distinct from upstream loaders that already return native reflectance (roughly ``0..1``, which leaves ``unit=None``), and never apply dataset normalization inside the dataset wrapper.

For radar (SAR) bands, leave ``wavelength_um`` as ``None`` and set ``unit`` to ``"db"`` or ``"linear_power"`` only when the dataset documentation confirms the physical scale. Otherwise leave ``unit=None`` rather than guessing. How a model handles undeclared SAR units depends on the wrapper: for example, SMARTIES raises ``UnsupportedNormalizationError`` under ``--normalization model`` instead of switching modes automatically, while OlmoEarth's default ``norm_from_pretrained="auto"`` uses dataset ``BandSpec`` statistics internally for undeclared SAR bands while still recording ``model_native``. See :ref:`input-normalization` for how models use these fields.

Use placeholder statistics until you register the dataset and measure them below.

Loader families and temporal datasets
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Inheriting from :class:`~geo_eval_harness.datasets.geobench_v1._V1Dataset` or :class:`~geo_eval_harness.datasets.geobench_v2._V2Dataset` supplies default ``data_root`` and ``get_dataset`` methods, so simple wrappers such as :file:`src/geo_eval_harness/datasets/flair2.py` only declare metadata:

* **GeoBench V1** (``m-`` prefix): subclass ``_V1Dataset`` to read JSON-metadata tar shards under ``data/classification_v1.0_wds/`` (or custom HDF5 with JSON metadata; pickle metadata is not supported).
* **GeoBench V2**: subclass ``_V2Dataset`` to wrap ``geobench_v2.datasets`` loaders over ``.tortilla`` files. Set ``band_order_strategy = "by_sensor"`` when the loader expects bands grouped by sensor, and override ``canonicalize_sample`` when keys, image pairs, or ignore labels need adapting (see :file:`src/geo_eval_harness/datasets/burn_scars.py` and :file:`src/geo_eval_harness/datasets/fotw.py`). Always check that returned channels match the requested ``BandSpec`` order.
* **Standalone datasets**: subclass ``BenchDataset`` directly, as in :file:`src/geo_eval_harness/datasets/resisc45.py` and :file:`src/geo_eval_harness/datasets/loveda.py`.
* **Time series**: GeoBench V2 wrappers inherit ``time_steps`` handling. Set ``multi_temporal = True`` if the upstream loader accepts ``num_time_steps``. For a standalone temporal dataset, add the keyword argument ``time_steps: int | None = None`` to ``get_dataset`` and implement frame selection and ordering. Follow the V2 convention of a snapshot for ``None`` or ``1`` and a time-first ``(T, C, H, W)`` stack for multiple frames.
* **Snapshot dates**: if you know the capture date, you can include a scalar ``doy`` (day of year, 1 to 366) with the snapshot. See :file:`src/geo_eval_harness/datasets/pastis.py`.

Band selection when the upstream loader has no ``bands`` argument
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

If the upstream loader accepts a band list, forward the selected ``source_name`` codes as :class:`~geo_eval_harness.datasets.EuroSAT` does. For fixed channels, follow :class:`~geo_eval_harness.datasets.RESISC45` and pass the caller's ``transform`` through ``select_bands`` from :file:`src/geo_eval_harness/datasets/_transforms.py`. The helper selects channels before resizing. When all channels stay in their original order, it returns the caller's transform unchanged, which is ``None`` only if the caller supplied no transform.

Register and wire up the download
---------------------------------

Register the wrapper and connect its download command **before** measuring band statistics, because ``scripts/compute_band_statistics.py`` loads the training split through the registry.

**1. Register the class** in ``_REGISTRY_SPEC`` in :file:`src/geo_eval_harness/datasets/loading.py`, mapping the dataset name to its submodule, class name, task, and ``geo-eval-harness download`` target:

.. code-block:: python

   "my_dataset": DatasetEntry("my_dataset", "MyDataset", "classification", "my_dataset"),

**2. Export the class** alphabetically in ``__all__`` inside :file:`src/geo_eval_harness/datasets/__init__.py` without adding a top-level import, because the module loads classes lazily via ``__getattr__``:

.. code-block:: python

   __all__ = [
       # Keep the existing exports.
       "MyDataset",
   ]

**3. Connect the download target** for ``DatasetEntry.download``:

* **GeoBench V1** (``"geobench_v1"``): publish the new JSON-metadata shards to the mirror, then set ``V1_HF_REVISION`` in :file:`src/geo_eval_harness/datasets/_v1_webdataset.py` to the full commit hash containing them. Add each new archive's SHA-256 digest and path to :file:`src/geo_eval_harness/checksums/geobench_v1.sha256`.
* **GeoBench V2** (``"geobench_v2"``): add a ``_V2Source`` row to ``_V2_SOURCES`` in :file:`src/geo_eval_harness/datasets/geobench_v2.py` (upstream class name, full Hugging Face commit hash, ``repo_id`` if not ``aialliance/<name>``, and ``val_split`` if not ``"validation"``) and list every ``.tortilla`` file's SHA-256 in :file:`src/geo_eval_harness/checksums/geobench_v2.sha256`.
* **Existing standalone target**: if another registered dataset downloads the same files (like ``eurosat-spatial`` reusing ``"eurosat"`` or ``bright-post-sar-rgb`` reusing ``"bright-post-sar"``), point ``DatasetEntry.download`` to that target with no new downloader code.
* **New standalone downloader**: add a ``download_<name>`` function to :file:`src/geo_eval_harness/download.py` (replacing hyphens with underscores). See ``download_resisc45`` and ``download_aid`` for torchgeo and pinned Hugging Face downloads with SHA-256 verification.

Download the files into ``data/`` before computing band statistics:

.. code-block:: console

   $ uv run geo-eval-harness download my_dataset

Compute the band statistics
---------------------------

Measure ``mean``, ``std``, ``min``, and ``max`` from the **train split only** on the loader's raw values (do not add normalization or pre-scaling in the wrapper; leave native reflectance loaders as returned), because the harness uses them for ``input.normalization: dataset`` and inspects raw ``max`` values and declared ``unit`` under ``input.normalization: model``. For segmentation datasets whose mask marks nodata pixels, pass ``--ignore-index`` so those pixels are excluded:

.. code-block:: console

   $ uv run python scripts/compute_band_statistics.py --dataset my_dataset
   # For segmentation datasets with a nodata ignore label:
   $ uv run python scripts/compute_band_statistics.py --dataset my_dataset --ignore-index 255

Because :file:`scripts/compute_band_statistics.py` prints ``wavelength_um`` but omits ``unit`` (such as SAR ``"db"``/``"linear_power"`` or optical ``"landsat_c2_l2_dn"``), copy **only the four numbers** (``mean``, ``std``, ``min``, ``max``) into your ``bands: ClassVar[list[BandSpec]]`` list so you do not lose non-numeric metadata, and note the measurement command in a comment.

Run the smoke test and write tests
----------------------------------

Run a smoke test into a scratch ``--output-dir`` so you do not append rows to tracked files under :file:`results/models/`.

Classification smoke test
^^^^^^^^^^^^^^^^^^^^^^^^^

Use ``imagestats`` to check the classification pipeline without downloading weights:

.. code-block:: console

   $ uv run geo-eval-harness datasets my_dataset
   $ uv run geo-eval-harness run --model imagestats --dataset my_dataset --device cpu \
       --methods knn --bootstrap-samples 10 --output-dir outputs/dataset_smoke --dry-run
   $ uv run geo-eval-harness run --model imagestats --dataset my_dataset --device cpu \
       --methods knn --bootstrap-samples 10 --output-dir outputs/dataset_smoke

Check :file:`outputs/dataset_smoke/models/imagestats.csv` for the expected ``dataset``, ``method`` (``knn5``), ``metric_name`` (``accuracy`` or ``micro_mAP``), finite score and bounds, and your ``n_train``, ``n_val``, and ``n_test`` counts.

Segmentation smoke test
^^^^^^^^^^^^^^^^^^^^^^^

Save the :download:`LoveDA example </examples/loveda-run.yaml>` as :file:`my_dataset_seg_smoke.yaml` and update ``datasets`` and ``input.bands`` for your dataset. It runs a randomly initialized ``timm/resnet18`` for one epoch on CPU, so use it to check the pipeline rather than estimate pretrained model accuracy:

.. code-block:: console

   $ uv run geo-eval-harness run --config my_dataset_seg_smoke.yaml \
       --output-dir outputs/dataset_smoke --dry-run
   $ uv run geo-eval-harness run --config my_dataset_seg_smoke.yaml \
       --output-dir outputs/dataset_smoke

Check :file:`outputs/dataset_smoke/models/resnet18.csv` for ``dataset: my_dataset``, ``method: seg-linear``, ``metric_name: mIoU``, finite score and bounds, and the expected split counts. See :doc:`segmentation-layers` for other backbones.

Offline unit tests and real-data split sizes
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Add fast offline tests in :file:`tests/test_<dataset>.py` using tiny local fixtures to check split selection, requested channel **order** (for example ``bands=("blue", "red")``, as in :file:`tests/test_loveda.py`), raw ``float32`` image dtype and shape, label or remapped mask shapes and ignore index, and missing-data errors matching that loader family (such as ``FileNotFoundError`` or ``torchgeo.datasets.DatasetNotFoundError``).

Also add your split counts to ``EXPECTED_SIZES`` in :file:`tests/test_split_sizes.py` and run both test commands locally:

.. code-block:: console

   $ uv run pytest --no-cov tests/test_my_dataset.py
   $ uv run pytest --no-cov tests/test_split_sizes.py -m slow -k my_dataset

.. _dataset-geography-extraction:

Add the geographic metadata
---------------------------

Every registered dataset needs a geographic record, even if the release has no coordinates. The extractor reads source files separately from ``get_dataset()``, so a working training loader does not tell it where to find locations. Check the layout under the dataset's ``data_root()`` and choose the matching path in :file:`src/geo_eval_harness/geography.py`:

* **GeoBench:** The V1 reader uses the affine ``transform`` and ``crs`` in JSON metadata from ``shard_*.tar`` or ``*.hdf5`` files. The V2 reader expects ``lon`` and ``lat`` columns in ``*.tortilla`` metadata.
* **Same samples, different split or dataset name:** Add the new name to ``GEO_ALIAS`` with the source dataset's name as its value. The extractor reads the source dataset, so its coordinate files must be available.
* **No sample coordinates:** Check the release metadata and image headers first. If neither provides locations, add the dataset name and the confirmed reason to ``NO_GEO``. An unrecognized file layout alone is not a reason to mark a dataset as missing coordinates.
* **Other layouts:** Check ``_extract_files`` for a matching reader. It recognizes specific GeoTIFF paths, not every directory containing TIFFs. For a new layout, register a reader as shown below.

Read a new file layout
^^^^^^^^^^^^^^^^^^^^^^

Suppose each sample has one georeferenced image under :file:`data/my_dataset/images/<split>/` and a separate mask. Select only the images so each sample contributes one location across the training, validation, and test splits. The existing ``extract_geotiffs`` helper reads raster origins, skips files without usable georeferencing, and reprojects to longitude and latitude in degrees (EPSG:4326). Define the reader above ``_NAMED_EXTRACTORS`` in :file:`src/geo_eval_harness/geography.py`:

.. code-block:: python

   def extract_my_dataset(directory: Path) -> dict[str, Any] | None:
       paths = sorted(directory.glob("images/*/*.tif"))
       if not paths:
           raise FileNotFoundError(f"No images under {directory / 'images'}")
       return extract_geotiffs(paths)

Add this entry to ``_NAMED_EXTRACTORS`` in the same module. The second value explains a ``no_geo`` record if the reader returns ``None``:

.. code-block:: python

   "my_dataset": (extract_my_dataset, "No image has a usable GeoTIFF transform and CRS."),

``_extract_files`` checks for ``*.tortilla``, ``shard_*.tar``, and ``*.hdf5`` before consulting ``_NAMED_EXTRACTORS``. If your dataset uses one of those filenames with a different schema, route it to your reader before the generic check.

For a coordinate table, follow ``_extract_planteur`` or ``_extract_landsatbench``. Return a dictionary with aligned one-dimensional NumPy arrays ``lon``, ``lat``, and ``place`` (use ``None`` for unknown place names), plus a ``version`` string identifying the source. Use one finite longitude in [-180, 180] and latitude in [-90, 90] per located sample, in deterministic order. The harness computes the bounding box, density bins, and continent shares.

Generate and verify the record
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For datasets with coordinates, the extractor uses `Natural Earth country boundaries <https://naturalearth.s3.amazonaws.com/110m_cultural/ne_110m_admin_0_countries.zip>`__ to count samples by continent. For offline extraction, place ``ne_110m_admin_0_countries.zip`` in ``$XDG_CACHE_HOME/geo_eval_harness/`` or, if ``XDG_CACHE_HOME`` is unset, ``~/.cache/geo_eval_harness/``. Otherwise the extractor downloads the ZIP on first use. Reading packaged records with ``load_geography()`` and checking coverage with ``--check`` require no download.

.. code-block:: console

   $ uv run python scripts/extract_dataset_geography.py --dataset my_dataset
   $ uv run python scripts/extract_dataset_geography.py --check
   $ uv run pytest --no-cov tests/test_geography.py

Check the record's ``status``, sample count ``n``, and ``bbox`` against the release. For a new reader, add a small local fixture that checks known coordinates and the sample count, as in ``test_openearthmap_sar_geography_skips_missing_tags_and_reprojects`` in :file:`tests/test_geography.py`. Commit :file:`my_dataset.json` and the updated :file:`index.json` under :file:`src/geo_eval_harness/_static/_dataset_geography/`. Do not commit the boundary archive.

Document and submit
-------------------

Update three documentation files before opening your pull request:

* :file:`docs/user/datasets.rst`: family table row, plus filesystem layout and ``download`` block for new targets.
* :file:`docs/api/datasets.rst`: an ``.. autoclass::`` entry.
* :file:`docs/user/changelog.rst`: a short entry under ``Unreleased``.

Run the repository checks and offline test suite:

.. code-block:: console

   $ uv run pre-commit run --all-files
   $ uv run pytest

Dataset contribution checklist
------------------------------

* Confirm ``get_dataset`` returns raw ``float32`` images and respects the requested band order, not just channel count.
* For classification, check that the label shape agrees with ``multilabel`` and that ``class_names`` follows label order.
* For segmentation, check the remapped mask class IDs and ignore value.
* Measure train-split ``BandSpec`` statistics on raw loader values, preserving optical wavelengths and any confirmed ``unit`` metadata (SAR units or ``landsat_c2_l2_dn``).
* Register the dataset, connect its download command, and document its source URL, license, and split definition.
* Run the geography extractor and commit both the dataset JSON record and the updated ``index.json`` (including for datasets with no coordinates).
* Add fast offline unit tests and update ``EXPECTED_SIZES`` in :file:`tests/test_split_sizes.py`, running the slow size test locally.
* Run a classification or segmentation smoke test into a scratch ``--output-dir`` and check the output row without editing tracked CSVs.
* Export the class lazily, update the dataset docs, API reference, and changelog, and confirm ``pre-commit`` and ``pytest`` pass locally.

A worked example
----------------

`#234 <https://github.com/torchgeo/geo-eval-harness/pull/234>`__ adds NWPU-RESISC45 and walks through every step on this page: a torchgeo wrapper whose upstream loader takes no ``bands`` argument, measured band statistics, a standalone download target, a ``no_geo`` record with the check that justified it, and offline unit tests. Read :file:`src/geo_eval_harness/datasets/resisc45.py` alongside this guide.
