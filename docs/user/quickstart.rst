Quickstart
==========

Follow :doc:`installation` to install ``geo-eval-harness``. If you use a uv checkout, activate its environment or prefix the CLI commands with ``uv run``.

Download data
-------------

Datasets live under ``./data/`` relative to the current working directory.
For a first run, download ``eurosat-spatial`` (EuroSAT with spatially disjoint splits):

.. code-block:: console

   $ geo-eval-harness download eurosat-spatial

Run a benchmark
---------------

Run Random Convolutional Features (RCF) from the same directory. RCF needs no pretrained weights. By default, image runs append to :file:`results/models/<model name>.csv`, where a checkout stores reference results. The installed package does not include those rows. Use ``--output-dir`` to keep your results separate:

.. code-block:: console

   $ geo-eval-harness run --model rcf --dataset eurosat-spatial --output-dir outputs/quickstart

With ``--device auto`` (the default), image runs prefer the current CUDA device, then MPS, then CPU.

Resume and inspect results
--------------------------

Each evaluation appends a row to :file:`outputs/quickstart/models/rcf.csv` as it finishes. To inspect the two probes separately and distinguish runs with different settings, display one row per measurement:

.. code-block:: python

   import pandas as pd

   df = pd.read_csv("outputs/quickstart/models/rcf.csv")
   print(df[["name", "dataset", "method", "metric_name", "metric_value",
             "ci_lower", "ci_upper", "config_hash"]])

For ``eurosat-spatial``, both the five-nearest-neighbor classifier (``knn5``) and the linear probe (``linear``) report held-out accuracy. A ``metric_value`` of 0.82 means that the probe classified 82% of test images correctly. The 95% confidence bounds come from 200 bootstrap resamples of the test set. See :doc:`methodology` for the evaluation procedure and :doc:`results-format` for the CSV columns and resume keys.

If interrupted, repeat the same command with ``--resume`` to skip completed measurements:

.. code-block:: console

   $ geo-eval-harness run --model rcf --dataset eurosat-spatial --output-dir outputs/quickstart --resume

To write all selected measurements to one CSV instead of using per-model files, specify an exact path with ``--output``.

Other datasets and models
-------------------------

Inspect the catalogs without loading models or data:

.. code-block:: console

   $ geo-eval-harness models
   $ geo-eval-harness models rcf
   $ geo-eval-harness datasets
   $ geo-eval-harness datasets eurosat-spatial

To also run a 13-class aerial segmentation dataset, download ``flair2`` from GeoBench V2 and run the pretrained ResNet-50 on both datasets (classification on ``eurosat-spatial``, segmentation on ``flair2``). The first run may download weights; segmentation runs much faster on a GPU:

.. code-block:: console

   $ geo-eval-harness download flair2
   $ geo-eval-harness run --model timm/resnet50 \
       --dataset eurosat-spatial --dataset flair2 --output-dir outputs/quickstart

See :doc:`datasets` for collection downloads and subsets. For example, ``download geobench_v2`` without a subset fetches the default GeoBench V2 collection.

Select just the probe you need:

.. code-block:: console

   $ geo-eval-harness run --model rcf --dataset eurosat-spatial --device cpu \
       --methods knn --bootstrap-samples 100 --output-dir outputs/probes
   $ geo-eval-harness run --model rcf --dataset eurosat-spatial --device cpu \
       --methods linear --output-dir outputs/probes

Use ``--knn-device cpu`` to keep KNN on CPU while extracting features on
another device.

Use a YAML file
---------------

Save the following as ``my-run.yaml``:

.. code-block:: yaml

   model:
     name: rcf
   datasets: [eurosat-spatial]
   classification:
     methods: [knn]
     bootstrap_samples: 100
   runtime:
     device: cpu
   output:
     file: outputs/my_run.csv

Validate without loading a model or data, then execute:

.. code-block:: console

   $ geo-eval-harness run --config my-run.yaml --dry-run
   $ geo-eval-harness run --config my-run.yaml

Explicit flags override YAML. Omitted YAML fields inherit model and dataset defaults; explicit ``null``, ``false``, and ``[]`` are preserved.

Run segmentation from YAML
^^^^^^^^^^^^^^^^^^^^^^^^^^

Save :download:`image-run.yaml </examples/image-run.yaml>` in the current directory. This example uses pretrained ResNet-50 on ``eurosat-spatial`` by default. If you downloaded ``flair2`` above, switch to segmentation by overriding just the dataset:

.. code-block:: console

   $ geo-eval-harness run --config image-run.yaml --dataset flair2 --output-dir outputs/segmentation --dry-run
   $ geo-eval-harness run --config image-run.yaml --dataset flair2 --output-dir outputs/segmentation

The example omits ``segmentation.layers`` so FPN uses the ResNet-50 preset's four spatial layers. Setting ``layers: []`` clears that selection and leaves the decoder without feature maps. Look for ``seg-fpn`` and ``mIoU`` in :file:`outputs/segmentation/models/resnet50.csv`.

See :doc:`configuration` for calibration, segmentation, temporal inputs, optional profiling, and intrinsic dimension.

Profile a model
---------------

The standalone profiler measures a fixed real dataset batch and writes
JSON to stdout:

.. code-block:: console

   $ geo-eval-harness profile --model rcf --dataset eurosat-spatial --device cpu \
       --batch-size 8 --warmup 1 --measurements 5 > profile.json

For synthetic per-sample compute accounting without dataset samples:

.. code-block:: console

   $ geo-eval-harness flops --model rcf --device cpu --band-configs rgb \
       --seg-heads --output results/my_compute_cost.csv

See :doc:`configuration` for the distinct profile and FLOPs YAML schemas.
