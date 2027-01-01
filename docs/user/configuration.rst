Configuration
=============

All commands use explicit flags and strict Pydantic-validated YAML.
``geo-eval-harness``, ``python -m geo_eval_harness``, and
``python -m geo_eval_harness.cli`` expose the same interface.

Commands that use ``docs/examples/`` paths run from the repository root. With an installed package, download :download:`image-run.yaml </examples/image-run.yaml>`, :download:`profile.yaml </examples/profile.yaml>` or :download:`flops.yaml </examples/flops.yaml>` and pass the local path to ``--config``.

For example:

.. code-block:: console

   $ geo-eval-harness run --model timm/resnet50 --dataset eurosat-spatial \
       --methods knn --bootstrap-samples 100 --device cpu --output-dir outputs/quickstart
   $ geo-eval-harness run --config docs/examples/image-run.yaml --methods linear --dry-run
   $ geo-eval-harness run --config-help

``--dry-run`` validates selections and prints reusable YAML without loading weights or dataset samples. For image runs, it checks explicit band names against each dataset's metadata and rejects model-native normalization when the preset declares it unsupported, as RCF does. These checks use resolved model and dataset defaults without writing those defaults into the output YAML. Custom model targets are not imported; constructor-specific requirements, including RGB-only inputs and weight-specific normalization, may still fail at runtime.

``run --config-help`` and ``flops --config-help`` print JSON schemas; each command's ``--help`` lists its flags.

Precedence and validation
-------------------------

Settings are resolved independently for each dataset, in this order from
lowest to highest priority:

1. Built-in schema defaults.
2. Model preset defaults.
3. The preset's defaults for that dataset.
4. Explicit values in the supplied YAML.
5. Explicit command-line flags.

Omitting a field is different from explicitly setting its default. For
example, omitting ``segmentation.layers`` keeps the preset's layers, while
``layers: []`` replaces them with an empty selection. ``image_size: null``
disables resizing, and ``cache_features: false`` disables feature caching.
Neither is silently replaced by a preset value. By default, mappings merge recursively, while lists and scalar values replace earlier values.

.. important::

   To keep the model settings from your YAML file, pass ``--config`` without ``--model``. For ``run``, ``profile``, and ``flops``, specifying ``--model`` replaces the **entire** YAML ``model`` section, including ``target`` and ``kwargs``, even if you repeat the same model name.

   For example, the :download:`LoveDA configuration </examples/loveda-run.yaml>` selects ``timm/resnet18`` with ``pretrained: false``. Adding ``--model timm/resnet18`` discards that setting, so the preset's ``pretrained: true`` takes effect and the run may download weights.

YAML must be a mapping with unique keys and known fields. Types are strict:
write ``false``, not ``"false"``, and numeric values without quotes.
Scientific notation such as ``1e-3`` is supported. Constructor options inside
``model.kwargs`` are passed to the selected constructor; they are not
additional benchmark configuration fields.

Every command configuration uses integer ``schema_version: 1`` by default. If supplied, the version must be the integer ``1``; ``1.0``, booleans, strings, and other versions are rejected.

Image runs
----------

A minimal run file selects a model and one or more datasets:

.. code-block:: yaml

   model:
     name: timm/resnet50
   datasets: [eurosat-spatial]

Run it with ``geo-eval-harness run --config my-run.yaml --output-dir outputs/quickstart``. A model selection is
a mapping with a ``name`` field.
Use ``datasets: [all]`` to select the image dataset catalog. On the CLI,
``--dataset`` is repeatable (here combining classification on ``eurosat-spatial`` with 13-class aerial segmentation on ``flair2``):

.. code-block:: console

   $ geo-eval-harness run --model timm/resnet50 \
       --dataset eurosat-spatial --dataset flair2 --output-dir outputs/quickstart

The :download:`image run example </examples/image-run.yaml>` omits ``segmentation.layers`` to inherit the model preset's spatial layers. Omit other fields to inherit their preset settings too.

Input and runtime
^^^^^^^^^^^^^^^^^

.. code-block:: yaml

   input:
     bands: rgb
     partition: default
     time_steps: null
     image_size: 224
     interpolation: bilinear
     normalization: dataset
   runtime:
     device: auto
     batch_size: 64
     workers: 4
     seed: 0
     verbose: false
     sample_cache: none
     sample_cache_dir: ~/.cache/geo_eval_harness/samples
     matmul_precision: highest

``bands`` accepts ``rgb``, ``all``, or an ordered YAML list of dataset band
names. The equivalent flag accepts comma-separated names, for example
``--bands red,green,blue``. Band names differ by dataset; see :doc:`datasets`.
``time_steps`` selects a positive temporal length where supported.
``image_size: null`` (``--image-size none``) retains native dimensions.
Interpolation is ``area``, ``bilinear``, ``bicubic``, or ``nearest`` and applies to images; segmentation masks are always resized with ``nearest-exact``, which samples each output pixel at its center like ``bilinear`` and ``bicubic`` do.

``runtime.sample_cache`` serves segmentation splits from a copy of the preprocessed samples (after band selection and resizing), so each sample is decoded once instead of once per epoch. ``disk`` writes ``.npy`` memory maps under ``sample_cache_dir`` (built once per dataset, split, bands, size, interpolation, and code/data fingerprint; concurrent runs share them through the OS page cache), ``host`` keeps them in process memory, and ``gpu`` on the training device. Images stay float32 and batch order matches the uncached loader exactly, so the setting does not change results or ``config_hash``. ``disk`` needs free disk space and benefits from free RAM; ``host`` and ``gpu`` need the whole split in RAM or device memory.

For ``run`` and ``profile``, ``--image-size`` accepts a positive integer or case-insensitive ``none``. FLOPs measurements require a concrete positive image size.

Torch execution uses one device policy across image runs, profiling, synthetic compute measurements, and intrinsic-dimension estimation. ``cpu`` uses CPU without checking CUDA. Image runs default to ``auto``, which prefers the current CUDA device, then MPS, then CPU. Explicit ``cuda`` selects the current CUDA device; ``cuda:N`` selects index N. Explicit ``mps`` resolves to ``mps:0`` on supported Macs. Explicit CUDA requests raise an error when CUDA is unavailable or the index is invalid.

Runtime flags are ``--device``, ``--batch-size``, ``--workers``, ``--seed``, ``--matmul-precision``, and ``--verbose`` / ``--no-verbose``. Input flags are ``--bands``, ``--partition``, ``--time-steps``, ``--image-size``, ``--interpolation``, and ``--normalization``.

.. _input-normalization:

Input normalization
^^^^^^^^^^^^^^^^^^^

Datasets return raw ``float32`` pixel values. The built-in default for ``input.normalization`` is ``dataset``, though a model preset or its per-dataset override may default to another choice.

.. list-table::
   :header-rows: 1
   :widths: 18 22 60

   * - YAML / flag
     - CSV / internal name
     - Behavior
   * - ``dataset``
     - ``bandspec_zscore``
     - Standardizes each channel using the dataset's train-split ``BandSpec`` ``mean`` and ``std`` (with a ``1e-8`` floor on ``std``). Held-out splits and individual images are not guaranteed to have zero mean, unit variance, or a Gaussian distribution.
   * - ``model``
     - ``model_native``
     - Selects the wrapper's pretraining normalization policy. The shared converter supports ``S2_DN``, ``REFLECTANCE_0_1``, and ``UINT8``. It infers source units for optical bands only and rejects SAR and elevation bands. For ``UINT8``, it divides byte inputs by 255 before applying the pretraining statistics; values converted from sensor counts can exceed 1. Other target scales and SAR conversions need a wrapper that handles them.
   * - ``minmax``
     - ``minmax``
     - Maps each channel's train-split ``BandSpec.min`` and ``BandSpec.max`` to ``0`` and ``1`` with no clipping, so held-out values outside the training range fall outside ``[0, 1]``.
   * - ``minmax_zscore``
     - ``minmax_zscore``
     - Applies ``minmax`` scaling and then standardizes with the correspondingly scaled train-split ``mean`` and ``std``. This ordinarily matches ``dataset`` except for floating-point rounding and ``1e-8`` denominator floors.
   * - ``none``
     - ``identity``
     - Disables the shared ``BenchModel`` preprocessing. It does not disable normalization implemented inside a wrapper and is not required for wrappers that own their preprocessing.

Selecting ``model`` requires a wrapper that supports it. An unsupported or incomplete policy can raise ``UnsupportedNormalizationError`` during config resolution, model construction, or the first forward pass. Wrappers with fixed preprocessing, such as OlmoEarth, apply it regardless of the requested setting. Their ``fixed_normalization`` label is used for CSV rows and resume lookups, but changing ``input.normalization`` can still trigger a rerun because it changes ``config_hash``. For custom wrappers, see :ref:`eval-normalization`.

Classification
^^^^^^^^^^^^^^

.. code-block:: yaml

   classification:
     methods: [knn, linear]
     knn_k: 5
     knn_device: null
     bootstrap_samples: 200
     feature_standardize: false
     linear:
       c_log10_start: -6.0
       c_log10_stop: 4.0
       c_count: 40
       refit_train_val: true
     calibration:
       n_bins_knn: null
       n_bins_linear: 15
       temp_scale: false
     few_shot:
       shots: [1, 5, 10, 20]
       episodes: 5
       c: 1.0

Select any of ``knn``, ``linear``, and ``few_shot`` with ``--methods``, for example ``--methods knn linear``.
Linear-only runs do not require a KNN result. ``--knn-k``,
``--knn-device``, and ``--bootstrap-samples`` override the corresponding
fields. A null KNN device inherits the feature-extraction device. On Apple Silicon, use ``run --device mps`` for feature extraction and KNN, or ``--knn-device mps`` to select MPS for KNN independently.

The linear probe selects regularization on validation data from ``c_count`` log-spaced values between the two log10 endpoints. All packaged image-model presets use 40 values from 10⁻⁶ to 10⁴; an explicit ``classification.linear`` section in the run YAML can override this grid for a study. The probe then optionally refits on train plus validation. ``--refit-train-val`` / ``--no-refit-train-val`` control that final refit. Temperature scaling
(``--temp-scale`` / ``--no-temp-scale``) requires linear probing and
``refit_train_val: false`` so validation logits stay held out.
``n_bins_knn: null`` uses ``knn_k + 1`` calibration bins.

``feature_standardize: true`` z-scores every embedding dimension with a mean and standard deviation fit on the training split, ``(x - mean) / sqrt(var + 1e-6)``, before KNN and the linear probe. Results are written under the methods ``knn<k>-std`` and ``linear-std``. Intrinsic-dimension and spectrum measurements use the unscaled embeddings.

.. _few-shot-protocol:

``few_shot`` trains the linear probe on balanced subsets of the training split (single-label datasets only). For each ``k`` in ``few_shot.shots`` and each episode seed below ``few_shot.episodes``, it draws ``k`` examples of every class and scores the test split. Episodes never use the validation split. With ``k >= 2``, C is chosen from the linear probe's grid by stratified ``min(k, 5)``-fold cross-validation inside the episode, with accuracy ties going to the smallest C; one-shot episodes use ``few_shot.c``.

Features are divided by their root mean squared distance from their mean so C has the same meaning for every model. That scale, and the ``feature_standardize`` statistics, are fit on the training rows of each probe, including each cross-validation fold. Classification runs read the training split in dataset order, so every model draws the same episodes, and for one seed a smaller ``k`` selects a subset of a larger one. A ``k`` above the smallest training class size is skipped with a warning and stays pending, so ``--resume`` reloads the dataset until it is removed from ``few_shot.shots``.

When few-shot episodes are the only pending work and the dataset lists its training labels without reading images (``BenchDataset.split_labels``), the run embeds only the training samples the episodes draw and the test split. Rows go to ``results/few_shot/<model name>.csv`` as ``linear-fewshot`` (``linear-fewshot-std`` with ``feature_standardize``) with ``shots`` and ``episode_seed`` columns. Their ``config_hash`` ignores ``knn_k``, ``calibration.n_bins_knn``, ``linear.refit_train_val``, and ``calibration.temp_scale``.

Segmentation
^^^^^^^^^^^^

.. code-block:: yaml

   segmentation:
     head: fpn
     neck: none
     neck_norm: layernorm
     upsampler: none
     weight_decay: 0.0
     head_dropout: 0.0
     # Omit layers to inherit the model preset's spatial layers.
     learning_rate: 1e-3
     epochs: 10
     early_stopping_patience: null
     batch_size: 64
     temporal_pool: mean
     scheduler: cosine
     cache_features: true
     cache_dtype: float16
     amp: fp16
     lora_rank: null
     lora_target_modules: null
     lora_alpha: 16.0
     lora_last_blocks: null
     backbone_learning_rate: null
     full_finetune: false
     feature_standardize: false
     gradient_checkpointing: false
     backbone_batch_size: null
     sweep_learning_rates: []
     sweep_weight_decays: [0.0]

These YAML settings apply to segmentation datasets, independently of
``classification.methods``. Supported heads are ``linear``, ``conv_block``,
``fpn``, ``dpt``, ``patch_linear``, ``upernet``, and ``unet``; not every head works with every
backbone. ``unet`` (:class:`~geo_eval_harness.models.UNetHead`) is a U-Net decoder with ``hidden_dim`` channels per stage that stops at the finest hooked map, like ``upernet``; it needs a feature pyramid, so ViT blocks require ``neck: vit``. ``neck: vit`` adds the ViT neck (:class:`~geo_eval_harness.models.ViTNeck`) before a ``linear``, ``fpn``, ``upernet``, or ``unet`` head. It takes either one feature map or four layers that share one resolution and is recorded as ``neck: vit`` in the result row (see :ref:`segmentation-setup-columns`). ``neck_norm: layernorm`` (default) applies a learnable per-position LayerNorm to each level before the neck; ``none`` reproduces the neck without it. ``upsampler: anyup`` (``upernet`` only, ``cache_features: false``) puts frozen pretrained AnyUp between the fused features and the classifier, guided by the input's RGB bands, recorded as ``upsampler: anyup`` in the result row; the pinned code and checkpoint download through ``torch.hub``. Omit ``layers`` to inherit the model's selection. An explicit
``[]`` clears it and is rejected by image segmentation, which requires explicit
feature layers. See
:doc:`segmentation-layers` for verified layer paths.

``runtime.batch_size`` controls image loading, feature extraction, and uncached training. ``segmentation.batch_size`` controls training on cached features. ``temporal_pool`` is ``mean`` or ``max``, ``scheduler`` is ``cosine`` or ``none``, and the cache dtype is ``float16`` or ``float32``.

Dataset wrappers map each dataset's unlabeled pixels to ``255``, which the cross-entropy loss and segmentation metrics ignore. This value is fixed. If you saved a copy of an older example, remove ``ignore_index`` from the ``segmentation`` section. The configuration validator rejects that key even when its value is ``255``.

Feature caches stay on the training device when they fit in available CUDA memory with 6 GiB reserved for decoder activations. Larger caches stay in host memory and transfer one batch at a time, preserving the configured precision.

On CUDA, ``amp: fp16`` (default) uses float16 autocast for the head during training and evaluation, with gradient scaling during training. Without feature caching, autocast also applies to the backbone. With caching, the harness extracts frozen backbone features in float32 and converts them to ``cache_dtype`` (default ``float16``) for storage.

If activations exceed the float16 range (maximum finite value 65,504), run in float32 at the cost of speed and memory. Quote ``"off"`` because the YAML loader reads unquoted ``off`` as a boolean. With cached features, also set ``cache_dtype: float32`` to prevent overflow during storage:

.. code-block:: yaml

   segmentation:
     amp: "off"
     cache_dtype: float32

At either precision, the harness skips training batches with non-finite backbone features before they reach the head's BatchNorm layers. It records the count in ``nonfinite_batches`` and fails the epoch if it skips more than 5% of batches for this reason. ``feature_standardize`` excludes samples with non-finite features from its statistics and applies the same 5% limit to samples. Non-finite features or logits during evaluation fail the run instead of scoring a constant prediction.

Segmentation confidence intervals use ``classification.bootstrap_samples``.

See :ref:`segmentation-model-selection` for the validation requirements, model-selection policy, and optional ``early_stopping_patience``.

Set ``lora_rank`` and ``backbone_learning_rate`` to fine-tune with LoRA adapters; this requires the ``lora`` extra. ``lora_target_modules`` is a regular expression that fully matches the adapted ``nn.Linear`` module names in the same namespace as ``layers``. Presets that support LoRA define the targets. Adapter updates are scaled by ``lora_alpha / lora_rank``.

``lora_last_blocks: k`` restricts adapters to the last ``k`` blocks. A block is the module path through its last numeric index, such as ``blocks.11`` or ``stages.3.blocks.26``; the attention and feed-forward halves of a Clay or CROMA ``transformer.layers.<k>`` pair count as one block. Earlier blocks stay frozen and skip the backward pass.

``full_finetune: true`` trains every backbone weight at ``backbone_learning_rate``. Both fine-tuning modes keep pretrained dropout and normalization statistics in eval mode. Result rows record ``adaptation: lora`` or ``adaptation: full``. Without LoRA, keep ``lora_alpha`` at its default and leave ``lora_last_blocks`` unset; set ``backbone_learning_rate`` only for a trainable backbone.

Fine-tuning reads images each epoch, so ``cache_features`` does not apply and ``runtime.batch_size`` controls training batches. A model whose forward pass disables gradients, for example with ``@torch.no_grad()``, is rejected at the first training step because its backbone would not train. See :ref:`segmentation-setup-columns` for the recorded settings.

``gradient_checkpointing: true`` checkpoints the backbone's transformer blocks while LoRA or full fine-tuning trains: their activations are recomputed in the backward pass instead of being stored, which cuts activation memory at the cost of about one extra backbone forward per step. Losses and gradients are unchanged up to floating-point reordering. It is supported for timm SwinV2 (timm's ``set_grad_checkpointing``), TerraTorch Prithvi-EO and OlmoEarth (each block wrapped with ``torch.utils.checkpoint``, ``use_reentrant=False``); any other backbone raises. It has no effect on a frozen backbone. The setting is recorded in ``config_hash``.

``backbone_batch_size: N`` runs a frozen backbone on ``N`` images at a time and concatenates the hooked features, so the head still trains on the full batch. Use it when the backbone's forward pass, not the head, runs out of memory (for example AnySat's per-pixel projectors on 512 px tiles). Features are unchanged; the setting is recorded in ``config_hash`` when set.

.. code-block:: yaml

   segmentation:
     head: upernet
     lora_rank: 8
     backbone_learning_rate: 1e-4

``feature_standardize: true`` z-scores every hooked feature channel with a mean and standard deviation fit on the training split, ``(x - mean) / sqrt(var + 1e-6)``, before the head (method suffix ``-std``). The statistics use every training position, from the feature cache or, with ``cache_features: false``, from one extra backbone pass over the training split. It requires a frozen backbone.

``sweep_learning_rates`` (with ``head: patch_linear``, no neck, frozen backbone) trains one LayerNorm + linear ``patch_linear`` probe per (learning rate, weight decay) cell of ``sweep_learning_rates`` x ``sweep_weight_decays`` in one vectorized pass, each with its own AdamW optimizer, gradient scaler, and cosine decay to zero. Every head keeps its best validation epoch; the head with the highest best-epoch validation mIoU is restored and alone scored on test. ``learning_rate`` and ``weight_decay`` are ignored; the selected values are written to ``best_lr`` and the ``selected`` epoch-metrics event. The method gains ``-sweep<n>`` with ``n`` cells. Together they reproduce UniverSat's ``LP_eval.py`` segmentation probe:

.. code-block:: yaml

   segmentation:
     head: patch_linear
     layers: [blocks.11]
     feature_standardize: true
     sweep_learning_rates: [1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2, 1e-1]
     sweep_weight_decays: [0.0, 0.01, 0.1]
     epochs: 50

Optional image measurements
^^^^^^^^^^^^^^^^^^^^^^^^^^^

During ``run``, ``profile`` and ``intrinsic_dim`` apply only to classification datasets. The runner skips both for segmentation datasets even when enabled. The standalone ``profile`` command is separate.

.. code-block:: yaml

   profile:
     enabled: false
     n_warmup: 3
     n_measure: 20
     cpu_throughput:
       enabled: false
       batch_size: 8
       n_warmup: 1
       n_measure: 5
       time_budget_s: 300.0
   intrinsic_dim:
     enabled: false
     estimators: [TwoNN, MLE, lPCA]
     splits: [train]
     max_samples: 10000
     device: null

``profile`` measures the model on a batch from each classification dataset's training split. ``intrinsic_dim`` estimates intrinsic dimension and computes feature-spectrum diagnostics separately for each selected split (``train``, ``val``, or ``test``). ``max_samples`` caps the number of embeddings per split and must be at least 2; ``null`` removes the cap.

``estimators`` accepts the ``torchid`` estimators ``lPCA``, ``TwoNN``, ``MLE``, ``CorrInt``, ``MiND_ML``, ``KNN``, ``DANCo``, and ``FisherS``. ``estimators: []`` requests only the feature-spectrum diagnostics.

Results and resume
^^^^^^^^^^^^^^^^^^

.. code-block:: yaml

   output:
     directory: results
     file: null
     resume: false
     epoch_metrics: null
     per_class_iou: false

``--output-dir`` sets ``output.directory``, the common root for all command outputs. Image runs append classification and segmentation CSVs under ``models/``, profiling CSVs under ``profiles/``, intrinsic-dimension CSVs under ``intrinsic_dim/``, and few-shot CSVs under ``few_shot/``. Filenames remain ``<model name>.csv``.

To keep every output from an image run outside the tracked reference results:

.. code-block:: bash

   geo-eval-harness run --config docs/examples/image-run.yaml \
     --output-dir outputs/my-run

The same flags apply to ``flops`` and standalone ``profile``. Beneath the root, they write ``compute_cost.csv`` and ``profile.json``, respectively. The CSV commands default to the ``results`` root; standalone profiling defaults to stdout when neither destination is supplied.

``--output`` / ``output.file`` selects an exact path, relative to the working directory or absolute. ``--output`` takes precedence over any directory, regardless of flag order, and a YAML ``output.file`` takes precedence over a YAML ``output.directory``. ``--output-dir`` without ``--output`` writes beneath that directory even when the YAML sets ``output.file``. For image runs, the explicit file combines all selected measurement kinds in one CSV.

``output.epoch_metrics`` names a JSON Lines file for per-epoch segmentation training records. It is unset by default and has no CLI flag; see :ref:`segmentation-epoch-metrics`.

``output.per_class_iou`` adds a row with each class's IoU next to each segmentation ``mIoU`` row. It is off by default and has no CLI flag; see :ref:`segmentation-per-class-iou`.

``--resume`` skips completed measurements. Enabling ``profile`` or ``intrinsic_dim`` does not invalidate existing classification scores. If you change timing settings or the sample cap, use a fresh ``--output-dir`` or ``--no-resume`` to remeasure, since resume checks metric names but not those settings. Completed evaluations are appended atomically before later evaluations run. See :doc:`results-format` for stored columns and keys.

Model presets and custom models
--------------------------------

``geo-eval-harness models`` lists packaged presets and
``geo-eval-harness models timm/resnet50`` displays one. Presets live under
:file:`src/geo_eval_harness/conf/model/`, including ``timm/`` and ``torchgeo/``
subdirectories. They are validated separately from run files:

.. code-block:: yaml

   name: my-model
   target: my_package.MyBenchModel
   seed_from_run: false
   kwargs:
     feature_dim: 256
   input:
     image_size: 224
   classification:
     linear:
       c_count: 20
   segmentation:
     head: linear
   dataset_overrides:
     caffe:
       input:
         image_size: 128

Only ``kwargs`` are constructor options. ``name``, ``target``,
``seed_from_run``, preprocessing/evaluation defaults, and dataset overrides
are preset metadata. ``seed_from_run: true`` explicitly injects the run seed
for constructors that support it, without interpolation.

A packaged preset may set ``dataset_overrides_from: <preset name>`` to share
that preset's ``dataset_overrides``; its own entries are merged on top.

For a one-off custom model, a run file can instead contain:

.. code-block:: yaml

   model:
     name: my-model
     target: my_package.MyBenchModel
     kwargs:
       feature_dim: 256
   datasets: [eurosat-spatial]

The target must be importable in the active Python environment. There is no
recursive instantiation inside ``kwargs``. Runtime ``BandSpec`` objects and
empirical-RCF datasets are passed explicitly to ``build_model``, never
serialized into YAML. See :doc:`/api/cli` for typed loading and resolution,
and :doc:`eval_own_model` for the model interface.

Standalone profiling
--------------------

Profiling preserves acquisition dates supplied by the dataset, including during FLOP counting and CPU measurements. Standalone JSON records include ``doy_sha256`` when date metadata is present.

``profile`` repeatedly measures one fixed real dataset batch, with the same model/dataset input-default resolution as an image run. It writes one JSON record to stdout by default. Use ``--output-dir`` to write ``profile.json`` beneath a directory, or ``--output`` for an exact filename; file output leaves stdout empty and replaces any existing JSON file.

.. code-block:: console

   $ geo-eval-harness profile --model rcf --dataset eurosat-spatial --device cpu \
       --batch-size 8 --warmup 1 --measurements 5 > profile.json
   $ geo-eval-harness profile --config docs/examples/profile.yaml --dry-run
   $ geo-eval-harness profile --model rcf --dataset eurosat-spatial --output-dir outputs/profile

Its YAML uses singular ``dataset`` and top-level measurement settings:

.. code-block:: yaml

   model:
     name: rcf
   dataset: eurosat-spatial
   input:
     bands: rgb
   runtime:
     device: cpu
     batch_size: 8
     seed: 0
   warmup: 1
   measurements: 5
   precision: float32
   count_flops: false
   output:
     directory: null
     file: null

It supports ``--model``, ``--dataset``, ``--device``, ``--batch-size``,
``--seed``, ``--bands``, ``--partition``, ``--image-size``,
``--interpolation``, and ``--normalization``. Timing options are
``--warmup`` and ``--measurements``. ``--precision`` is ``float32``,
``float16``, or ``bfloat16``. Reduced precision uses PyTorch autocast;
operation support depends on the model and device.
``--count-flops`` / ``--no-count-flops`` add or omit FLOP counting.
The JSON includes effective preprocessing, device, precision, timing, and
memory metadata. Local dataset samples must already be available.
Use ``--device mps`` to profile on an Apple GPU. CUDA and MPS timings include synchronization after warmup and after each measured forward pass. Peak allocated and reserved memory are available on CUDA and on MPS with PyTorch 2.13 or later. Other devices and older MPS builds report null for these fields.

In the JSON record, ``normalization`` reports the wrapper's normalization policy, while ``model_config.input.normalization`` retains the requested setting used to compute ``model_config_hash``. For example, requesting ``dataset`` gives ``identity`` for ImageStats and ``model_native`` for OlmoEarth.

The top-level ``input_normalization`` matches ``normalization`` unless the preset or your configuration sets ``model.kwargs.input_normalization``. For timm models, check this field for ``imagenet``, ``timm_default``, or ``none`` because these options override the shared preprocessing.

Synthetic compute measurements
-------------------------------

``flops`` measures backbone and probe compute from synthetic tensors and
appends to ``results/compute_cost.csv`` by default. It reads dataset band
metadata but not samples. Model weights may still need downloading unless
the selected model is an offline baseline or already cached.

.. code-block:: console

   $ geo-eval-harness flops --config docs/examples/flops.yaml --dry-run
   $ geo-eval-harness flops --model rcf --device cpu --band-configs rgb \
       --seg-heads --output results/my_compute_cost.csv

Its YAML schema is independent of image runs:

.. code-block:: yaml

   model:
     name: rcf
   runtime:
     device: cpu
     seed: 0
     verbose: true
   input:
     band_source: cloudsen12
     band_configs: [rgb, s2]
     image_size: 224
     normalization: dataset
   classification:
     head: linear
     num_classes: 10
   segmentation:
     heads: [fpn, dpt]
     band_configs: [rgb, s2]
     num_classes: 4
     neck_policy: preset
   timing:
     batch_size: 64
     n_warmup: 3
     n_measure: 20
   output:
     directory: results
     file: null
     resume: true

By default, Sentinel-1 checkpoints use both VV and VH from Kuro Siwo. Fixed multispectral checkpoints use all CloudSen12 bands, and RGB-only modalities use RGB. An optical preset can set ``flops_band_config`` to ``rgb`` or ``all`` to select one input for the FLOPs command and compute sweep. Other models measure both RGB and all twelve CloudSen12 bands. Use ``--band-source`` and ``--band-configs`` to override these choices. Both ``all`` and ``s2`` select every source band. Segmentation uses the selected inputs unless you specify ``--seg-band-configs``.
``--image-size`` must be positive; synthetic inputs cannot use native
dataset dimensions. ``--normalization`` has the same five choices as image
runs. ``--probe-head`` is ``linear`` or ``mlp``, and
``--probe-num-classes`` sets the classification output width.

Use ``--seg-heads`` with any of ``linear``, ``conv_block``, ``fpn``, ``dpt``, ``patch_linear``, ``upernet``, and ``unet``; supplying the flag without values disables segmentation. ``--seg-band-configs`` likewise accepts an empty selection.
``--seg-num-classes``, ``--seg-layers``, and ``--temporal-pool`` configure
segmentation accounting. YAML may include a ``segmentation.probe`` block
with the image segmentation fields. Omitted probe layers inherit model
and dataset defaults; explicit ``[]`` clears them.

``segmentation.neck_policy: auto`` (``--seg-neck-policy auto``) inspects the configured feature maps to choose the ViT pyramid neck for one or four equal-resolution transformer maps, or the ``vit_fine`` neck for three equal-resolution maps followed by a finer map. Native feature pyramids retain their spatial scales. An explicit non-default ``probe.neck`` is preserved. The linear segmentation head also accepts the ViT neck.

Segmentation rows count the complete backbone, neck, and decoder forward pass and time that same inference path in float32. ``gflops_head`` includes the neck; ``gflops_total`` includes the backbone, neck, and head. Rows record the actual hooked ``feature_shapes``, ``layers``, ``neck``, GPU name, precision, and timing batch size. ``n_tokens`` counts patch tokens, including padded edge patches for dynamic ViTs and separate spectral-group tokens for grouped encoders. It is omitted when the model defines patch size in meters instead of pixels. FLOP totals cover registered PyTorch operators, so unregistered operations can make them lower bounds.

Resume identifies the resolved model, settings, hardware, and image size with ``config_hash``. Changing resolution, probe settings, timing, or GPU starts a distinct measurement.

``measurement_variant`` records whether the measured model is a packaged preset as shipped. ``flops`` writes ``catalog`` when ``model`` names a preset without ``target`` or ``kwargs``, and ``custom`` otherwise, including the image-size adaptations that the compute sweep below passes through ``model.kwargs``. Image size, band selection, normalization, and timing have their own columns and do not change the label. The curated rows in the committed ``results/compute_cost.csv`` are labeled as described in ``results/compute_cost.md``: ``catalog`` for the 12 November 2026 sweep's catalog presets with its image-size adaptations, ``s2_patch80_reference`` for AnySat classification with an 80 m (8-pixel) Sentinel-2 patch instead of the preset's 10 m patch, and ``legacy_unverified`` for rows without ``config_hash`` or hardware metadata.

``python experiments/run_compute_cost_sweep.py --image-sizes 224 256 512 --heads linear upernet unet --device cuda:0 --output results/compute_sweep`` runs the current image-model catalog sequentially on one GPU. It uses batch size 1, five warmup passes, twenty timed passes, four output classes, and automatic neck selection. Wrapper resize settings and fixed encoder image grids, including SMARTIES' and Clay's positional grids, follow the requested image dimensions; the encoder's learned patch stride stays unchanged. Swin models use timm's dynamic window padding (``model.kwargs.dynamic_img_size: true``) to support grids that do not divide their pretrained attention windows. Panopticon uses the nearest multiple of its 14-pixel patch stride (224, 252, and 518 for the default sweep); CSV rows label those actual image sizes. EarthLoc is measured once at its native 320-pixel input because its learned spatial aggregation fixes that grid. TerraFM keeps the pretrained position tensor and uses its forward-time interpolation at the requested image size; wrapper resizing is disabled. Unsupported image grids remain missing cells with their errors in the logs. AnySat and UniverSat use their native sensor GSD, so increasing image size increases ground extent instead of inheriting dataset overrides that assume a fixed-tile resize. ``manifest.json`` lists the requested cells and benchmark names without matching configurations. ``coverage.json`` records measured and missing cells for every attempted model/band/size job. Models without declared spatial taps receive classification measurements only. A failed decoder does not prevent attempts for the other decoders.

``--timing-batch-size``, ``--n-warmup``, and ``--n-measure`` control timing;
FLOPs are always counted for one sample. ``--output-dir`` relocates ``compute_cost.csv``, ``--output`` selects an exact CSV path, and ``--no-resume`` disables the default per-cell resume behavior.
``--model-target`` and ``--model-kwargs`` accept a custom constructor and a
YAML mapping of constructor options; reusable custom models can use
``model.target`` and ``model.kwargs`` in the file instead.
