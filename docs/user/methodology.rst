Evaluation methodology
======================

Classification evaluates frozen backbone features with KNN or linear probes. Segmentation trains a decoder with a frozen backbone, LoRA adapters, or full backbone fine-tuning. Each dataset gets a new model instance with its selected bands.

Overview
--------

The benchmark loads a pre-trained backbone and one or more geospatial
datasets.  Depending on whether a dataset provides per-pixel masks
(segmentation) or per-image labels (classification), a different
evaluation path is taken:

.. list-table::
   :header-rows: 1
   :widths: 25 50 25

   * - Dataset type
     - Methods
     - Primary metric
   * - Classification (single-label)
     - ``knn5``, ``linear``, ``linear-fewshot`` (optional)
     - accuracy
   * - Classification (multi-label)
     - ``knn5``, ``linear``
     - micro-mAP
   * - Segmentation
     - ``seg-<head>`` (linear, conv_block, fpn, dpt, patch_linear, upernet, unet)
     - mIoU

For single-label classification, ``--methods few_shot`` fits a linear probe on a fixed number of training examples per class and reports test accuracy for each episode. Episodes do not use the validation split. See the :ref:`few-shot protocol <few-shot-protocol>` for sampling and regularization selection.

An embedding may have hundreds of coordinates even when the data vary along far fewer independent directions. To estimate that number, set ``intrinsic_dim: {enabled: true}`` in the run YAML. See :doc:`/api/intrinsic_dim` for the estimators and where their results are saved.

Feature extraction (classification)
-----------------------------------

For classification tasks, features are extracted **once** per split and
reused by both KNN and the linear probe.

1. The backbone is placed in ``eval()`` mode and features are extracted under ``torch.inference_mode``.
2. ``forward_batch`` receives the images and optional day-of-year metadata. Its default implementation calls ``forward_patch_features``, returning embeddings of shape ``(B, K)``.
3. 3-D outputs ``(B, tokens, K)`` (typical of ViT models) are
   **mean-pooled** across the token dimension to a single ``(B, K)``
   vector.
4. Embeddings and labels are concatenated across batches into NumPy
   arrays for downstream evaluation.

Feature-spectrum diagnostics
----------------------------

With ``intrinsic_dim.enabled`` enabled, each selected split also emits five
scale-invariant diagnostics from the **centered** embedding matrix.  Let
``s_i`` be its singular values and let

.. math::

   p_i = \frac{s_i^2}{\sum_j s_j^2}

be the fraction of feature variance carried by principal component ``i``.
The reported metrics are:

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Metric
     - Definition
   * - ``effective_rank``
     - :math:`\exp(-\sum_{i:p_i>0} p_i \log p_i)`, the exponential spectral entropy.
   * - ``participation_ratio``
     - :math:`1 / \sum_i p_i^2`, an alternative effective dimensionality.
   * - ``pc1_variance_ratio``
     - :math:`p_1`, the variance explained by the leading principal component.
   * - ``pc10_variance_ratio``
     - :math:`\sum_{i=1}^{\min(10,d)} p_i`, the cumulative variance explained by
       the first ten components (or all components when ``d < 10``).
   * - ``spectral_anisotropy``
     - :math:`(d_{\text{eff}} p_1 - 1)/(d_{\text{eff}} - 1)`, leading-component
       dominance normalized so an isotropic spectrum is 0 and a rank-one
       spectrum is 1, where :math:`d_{\text{eff}} = \min(d, n - 1)` is the
       number of singular values centering can leave nonzero. Normalizing by
       the raw feature dimension ``d`` instead would give small splits
       (``n <= d``) an anisotropy floor above zero even for isotropic data.
       The ``d_eff <= 1`` convention is 0 because no direction can dominate
       another.

The same deterministic ``max_samples`` cap and seed used for intrinsic dimension are applied before centering. Non-finite inputs and fewer than two samples raise an error rather than producing a plausible-looking diagnostic. Features with zero total variance are written as NaN rows with a warning.

KNN (k=5)
---------

**Method name:** ``knn<k>`` (``knn5`` by default).  A non-parametric baseline that measures how well the feature space clusters by class.

Procedure
^^^^^^^^^

1. Extract train and test embeddings (see above).
2. Fit a nearest-neighbor classifier (default **k = 5**, configurable with ``classification.knn_k``)
   (:class:`~geo_eval_harness.knn.KNNClassifier`) on the train embeddings.
3. Predict labels for every test sample.
4. Compute test-set accuracy (or micro-mAP for multilabel datasets).
5. Compute **95% bootstrap confidence intervals**
   (``classification.bootstrap_samples`` resamples, default ``200``) by resampling test
   predictions with replacement.

Key details
^^^^^^^^^^^

* The runner does not tune ``knn_k``. It uses ``min(knn_k, n_train)`` neighbors, where ``n_train`` is the number of training examples. With three training examples and ``knn_k: 5``, all three vote, but the CSV method remains ``knn5``.
* No validation use — the validation split is extracted but ignored.
* Neighbors come from exact brute-force L2 search in PyTorch, which runs on CPU or GPU.
* Feature vectors are cast to ``float32``.
* Embeddings are used as-is unless ``classification.feature_standardize`` is set (method name ``knn<k>-std``).

Linear probe (logistic regression)
----------------------------------

**Method name:** ``linear``.  Multinomial logistic regression trained on
top of frozen features — the standard linear-evaluation protocol.

Procedure
^^^^^^^^^

1. Extract train, validation, and test embeddings.
2. **Hyperparameter sweep:** train one logistic regression per ``C``
   value in a log-spaced grid
   (``classification.linear``, default 40 values from 10⁻⁶ to 10⁴).
   Each model is evaluated on the validation set to pick the best ``C``.
3. **Final model:** retrain with the chosen ``C``, optionally on
   ``train ∪ val`` (``classification.linear.refit_train_val: true``, the default).
4. Evaluate on the test set; report accuracy / micro-mAP with 95%
   bootstrap confidence intervals.

Implementation
^^^^^^^^^^^^^^

:class:`~geo_eval_harness.linear.LogisticRegression` is a custom PyTorch
implementation matching scikit-learn's objective scaling:

.. math::

   \mathrm{loss} \;=\; \frac{1}{n}\,\mathrm{CrossEntropy}
                       \;+\; \frac{1}{n}\cdot\frac{1}{2C}\,\|W\|^2

Multi-label datasets fit one sigmoid output per class with binary cross-entropy averaged over samples and classes, and the penalty's ``1/n`` factor becomes ``1/(n × num_classes)``.

* **Architecture:** a single ``nn.Linear(K, num_classes)`` (weight + bias).
* **Solver (sweep):** L-BFGS with strong-Wolfe line search,
  ``max_iter=2000``, ``tol=1e-6``.
* **Solver (final):** same, but ``max_iter=4000`` for tighter convergence.
* **Solver selection:** ``run`` uses L-BFGS. Only the Python :class:`~geo_eval_harness.linear.LogisticRegression` constructor accepts ``solver="adam"`` for mini-batch optimization. There is no solver option in the run YAML or CLI.
* **No feature standardization by default** — embeddings are used as-is.
  ``classification.feature_standardize: true`` z-scores each dimension with
  training-split statistics first (method name ``linear-std``).
* **Float32 matrix multiplication precision** is selected with ``--matmul-precision highest|high|medium`` or YAML ``runtime.matmul_precision``. The default, ``highest``, uses full float32 precision; ``high`` and ``medium`` allow lower internal precision on supported hardware. One setting applies before feature extraction and training, and changing it changes the resume hash.

Hyperparameters
^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 25 25 50

   * - Parameter
     - Default
     - Description
   * - ``classification.linear.c_log10_start``, ``c_log10_stop``, ``c_count``
     - ``-6``, ``4``, ``40``
     - log₁₀ start, stop, and number of ``C`` values
   * - ``classification.linear.refit_train_val``
     - ``true``
     - merge train + val for final model training
   * - ``classification.bootstrap_samples``
     - ``200``
     - bootstrap resamples for the confidence interval
   * - ``classification.feature_standardize``
     - ``false``
     - z-score embeddings with train-split statistics before KNN and the linear probe

Classification calibration
--------------------------

KNN and linear probes, including few-shot probes, report how closely predicted probabilities match observed frequencies on the test split.

* **Single-label:** group predictions by the probability assigned to the predicted class. Within each bin, compare mean confidence with the fraction of predictions that are correct.
* **Multilabel:** for each label, bin its predicted probabilities and compare each bin's mean probability with the fraction of positive examples. Compute each calibration error separately per label, then average it equally across labels with both positive and negative test examples. This differs from the micro-averaged primary metric. If no label qualifies, the calibration errors are ``NaN``.

The CSV reports three summaries of the absolute gaps between predicted and observed frequencies: expected calibration error (``ece``), root mean square calibration error (``rms_ce``), and maximum calibration error (``mce``). The first two weight bins by their sample counts. By default, KNN uses the requested ``knn_k + 1`` bins and linear probes use 15.

For the standard linear probe, temperature scaling fits a single temperature on validation logits and reports additional test calibration errors with the ``_ts`` suffix. It requires a held-out validation split. With the default settings, pass ``--temp-scale --no-refit-train-val`` together so the final fit does not reuse the validation examples.

Segmentation probes
-------------------

:class:`~geo_eval_harness.segmentation_probe.SegmentationProbe` uses forward hooks to collect the outputs of ``segmentation.layers`` in coarse-to-fine order. The probe converts channels-last maps to ``(B, C, H, W)`` and reshapes pooled vectors to ``(B, C, 1, 1)``. For token sequences, it uses the wrapper's ``tokens_to_grid`` method if available. Otherwise, it accounts for prefix tokens before reshaping the patch tokens into a square grid. See :doc:`segmentation-layers` for layer names, layout declarations, and examples.

:class:`~geo_eval_harness.segmentation_task.SegmentationSolver` trains the head and optional neck. The backbone stays frozen unless the run enables LoRA or full fine-tuning.

Linear segmentation probe
^^^^^^^^^^^^^^^^^^^^^^^^^

**Method name:** ``seg-linear``
(``segmentation: {head: linear}`` in YAML).
A lightweight per-pixel linear classifier per layer, with multi-layer
fusion via learned scalar weights.

* Per layer: ``BatchNorm2d → Conv2d(C, num_classes, 1×1)`` (a per-pixel
  linear classifier).
* Each layer's logits are bilinearly upsampled to the input resolution.
* Multi-layer logits are combined via a learned scalar ``scale_weights``
  parameter.

Convolutional probe
^^^^^^^^^^^^^^^^^^^

**Method name:** ``seg-conv_block``
(``segmentation: {head: conv_block}`` in YAML).
Slightly more expressive: projects and fuses multi-scale features
before classification, testing whether the backbone captures
complementary information at different depths.

1. Per layer: ``Conv2d(C, hidden_dim, 1×1, bias=False) → BatchNorm2d → SiLU``.
2. Bilinearly upsample all projected maps to the largest spatial resolution among them.
3. Concatenate along the channel dimension to
   ``(B, hidden_dim × num_layers, H, W)``.
4. ``Conv2d(hidden_dim × num_layers, num_classes, 1×1)`` to produce
   logits, then upsample to the input resolution.

FPN probe
^^^^^^^^^

**Method name:** ``seg-fpn`` (YAML ``segmentation: {head: fpn}``).
A Feature-Pyramid-Network-style top-down decoder that fuses multi-scale
maps in coarse-to-fine order — matching common dense-prediction
literature.

1. Layers must be supplied in **coarse-to-fine** order (deepest /
   lowest-resolution first, e.g. ``["layer4", "layer3", "layer2", "layer1"]``
   for a ResNet).
2. Each layer passes through ``BatchNorm2d`` and is projected to ``hidden_dim`` channels via a lateral 1×1 conv.
3. **Top-down pathway:** starting from the coarsest scale, each level is resized to the next finer level's resolution and added to that lateral output.
4. Each merged level is refined with ``3×3 conv → BatchNorm2d → ReLU``.
5. All refined levels are upsampled to the finest spatial resolution,
   concatenated, and passed through a 1×1 conv to per-pixel class logits.
6. Logits are bilinearly upsampled to the input resolution.

DPT probe
^^^^^^^^^

**Method name:** ``seg-dpt`` (YAML ``segmentation: {head: dpt}``).
The DPT decoder (:class:`~geo_eval_harness.models.DPTHead`) projects and resamples four backbone layers, then combines them with residual convolutional fusion blocks. Supply layers in coarse-to-fine order.

UPerNet probe
^^^^^^^^^^^^^

**Method name:** ``seg-upernet`` (YAML ``segmentation: {head: upernet}``).
A UPerNet decoder (:class:`~geo_eval_harness.models.UPerNetHead`) wrapping the ``transformers`` reference implementation: a pyramid pooling module on the coarsest layer feeds an FPN over the other layers, and all levels are fused before a 1×1 classifier. Layers are coarse-to-fine and may share one resolution (ViT blocks) or form a pyramid. Its pool-scale-1 branch applies BatchNorm to a 1×1 map, so a final training batch of one sample is skipped. A training batch size below two is rejected before training, and a run fails if any epoch has no usable training batch (for example, a one-sample training split) rather than reporting an untrained head.

ViT neck
^^^^^^^^

**Method name:** ``seg-<head>``, setup column ``neck: vit`` (YAML ``segmentation: {head: upernet, neck: vit}``; ``linear``, ``fpn``, and ``unet`` also accept it).
Plain ViTs give every hooked block on one patch grid, so a pyramid head would compute logits at 1/16 (patch 16) of the input and upsample them. The ViT neck (:class:`~geo_eval_harness.models.ViTNeck`, mmsegmentation's ``Feature2Pyramid``) rescales four coarse-to-fine blocks by 1/2, 1, 2, and 4 (max-pool, identity, one 2×2 transposed conv, two 2×2 transposed convs with BatchNorm and GELU), giving strides 32, 16, 8, and 4 like a ConvNeXt or Swin backbone. By default (``neck_norm: layernorm``) each level first passes a learnable per-position LayerNorm over channels, because raw block outputs of some ViTs (for example OlmoEarth) carry outlier channels that the max-pool level would pass into UPerNet's BatchNorm. It is randomly initialized, trains with the head at ``learning_rate``, and works with feature caching and LoRA. Backbones whose layers already differ in resolution are rejected.

``neck: vit_fine`` (setup column ``neck`` = ``vit_fine``) is for backbones that also produce a finer output map than their trunk, such as UniverSat's block-14 output tokens. The first three layers are trunk blocks on one grid and fill the 1/2, 1, and 2 levels as above; the last layer replaces the two transposed convs as the finest level, bilinearly resized to 4× the trunk grid unless it is already there (UniverSat's ``output_scale: 4``).

With ``neck: vit`` and a single layer the neck builds all four levels from that one map, the ViTDet simple feature pyramid (e.g. ``layers: [model.model.blocks.14]`` for UniverSat's output tokens alone).

LoRA fine-tuning
^^^^^^^^^^^^^^^^

**Method name:** ``seg-<head>``, setup column ``adaptation: lora`` (YAML ``segmentation.lora_rank``).
Any head can train together with low-rank adapters on backbone ``nn.Linear`` layers selected by ``segmentation.lora_target_modules``; all pretrained backbone weights stay frozen. Adapters come from PEFT with its default initialization (Kaiming-uniform ``A``, zero ``B``, no dropout), so training starts from the pretrained model. torchvision's Swin attention reads its ``qkv`` and ``proj`` weights directly instead of calling those layers, so those two projections receive an equivalent weight parametrization instead of a PEFT adapter. Presets target transformer attention and MLP projections (ConvNeXt: MLP projections only); embedding layers, DOFA's wavelength weight generator, and unused decoders are not adapted. The head trains at ``learning_rate`` and the adapters at ``backbone_learning_rate``. During training the backbone stays in eval mode except for its adapters, so pretrained dropout, stochastic depth, and normalization statistics behave as at inference. Evaluation follows :ref:`segmentation-model-selection`.

Training & evaluation (all heads)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* **Optimizer:** AdamW over the decoder and neck, plus LoRA adapters or all backbone weights when fine-tuning is enabled.
* **Loss:** ``CrossEntropyLoss(ignore_index=255)`` so unlabeled pixels
  are excluded from both loss and metric computation.
* **Schedule:** cosine decay to 1e-6 by default
  (``segmentation.scheduler``); ``none`` disables.
* **Metric:** mean Intersection-over-Union (mIoU) via ``torchmetrics.classification.MulticlassJaccardIndex``.  Frequency-weighted IoU plus Boundary IoU and macro precision / recall / F1 are also reported in the result row (see :doc:`results-format`).
* **Uncertainty:** 95% bootstrap confidence intervals resample held-out
  images and recompute dataset-level mIoU from their aggregated confusion
  matrices.

Boundary IoU measures overlap within each class's inner contour band, following `Cheng et al. (CVPR 2021) <https://arxiv.org/abs/2103.16562>`__. The band width is 2% of the image diagonal, rounded to at least one pixel. Intersections and unions accumulate over the dataset before averaging across classes with a nonempty union. Pixels within one band width of an ignored target are excluded so predictions in unlabeled regions cannot alter the score. Image borders count as contours.

.. _segmentation-model-selection:

Model selection
^^^^^^^^^^^^^^^

By default, all segmentation heads train for every configured epoch. After training, the solver restores the completed epoch with the highest validation dataset-level macro mIoU; ties retain the earliest epoch. Selection uses no test metrics. All test metrics and bootstrap confusion matrices use the restored state, on both loader and cached-feature paths. There is no configurable final-epoch option.

``segmentation.early_stopping_patience`` (default ``null``, off) stops training once validation mIoU has not strictly improved for that many epochs; a tie does not count as an improvement. The learning-rate schedule still spans ``epochs``, so a stopped run matches the first epochs of the full run, and selection and test evaluation are unchanged. Early stopping requires validation; without it, training runs every epoch.

Benchmark runs require a non-empty validation loader before training or feature extraction. Direct solver calls may omit validation and retain the final epoch; supplied validation must be non-empty. Non-finite validation mIoU raises an error. A failed run does not write a successful result.

After fitting, :class:`~geo_eval_harness.segmentation_task.SegmentationSolver` exposes:

* ``best_epoch``: the selected epoch, numbered from one.
* ``best_val_score``: the selected validation score, the dataset-level macro mIoU for segmentation.
* ``val_history``: every epoch's validation mIoU in chronological order.
* ``epoch_history``: one :class:`~geo_eval_harness.segmentation_task.EpochRecord` per epoch with training and validation loss, validation mIoU, learning rates, step counts, wall time, and peak CUDA memory.

Each fit call resets these attributes. Without validation, ``best_epoch`` and ``best_val_score`` are ``None``, ``val_history`` is empty, and epoch records have no validation values. ``fit`` and ``fit_cached`` accept an ``on_epoch`` callback that receives each record before epoch selection; ``output.epoch_metrics`` uses it to stream curves (see :ref:`segmentation-epoch-metrics`).

The solver keeps one independent CPU snapshot of the selected state: head parameters and buffers, trainable backbone parameters, and backbone buffers. Restoration copies values into the existing model tensors without replacing modules or hooks. Frozen backbone weights are not copied. The snapshot is for evaluation, not for resuming training.

With a probe sweep (``segmentation.sweep_learning_rates``), :class:`~geo_eval_harness.segmentation_task.SweepSegmentationSolver` applies the same rule per head: each head keeps a snapshot of its own best validation epoch, and the head whose best epoch scores highest (ties: first in learning-rate-major grid order) is restored and alone evaluated on test. ``best_epoch`` and ``best_val_score`` describe that head; ``head_val_history`` holds every head's validation mIoU per epoch; ``val_history`` holds the best head's score per epoch. The decay is a per-epoch cosine to zero (UniverSat ``LP_eval.py``) rather than to 1e-6.

.. _pixelwise-regression:

Pixelwise regression
^^^^^^^^^^^^^^^^^^^^

Datasets with task ``pixelwise_regression`` reuse the segmentation probe, head, and ``segmentation`` settings with one output channel, trained with MSE on float targets. The loader normalizes each target with the dataset's ``target_normalization``, which min-max scales the target with ``minimum`` and ``maximum`` and then z-scores it with ``mean`` and ``std``, the statistics of the scaled targets, the way ImageNet statistics apply after dividing pixels by 255. ``regression.clip_targets: true`` clamps training targets to ``[minimum, maximum]`` before the z-score and appends ``-clip`` to the method; validation, model selection, and test metrics always use the unclipped targets. Resizing uses ``bilinear`` for these targets, and sample and feature caches keep them as float32.

Metrics invert the normalization on predictions and targets, so the reported RMSE is in the dataset's units and pooled over every test pixel. Images within a split share one size, so this is the square root of the mean per-image MSE; the 95% bootstrap interval resamples images and recomputes the same pooled value. Model selection follows :ref:`segmentation-model-selection` with the lowest validation RMSE (``best_val_score``), and ``val_history`` holds validation RMSE. Result rows use method ``reg-<head>``, ``metric_name`` ``RMSE``, and ``selection_metric`` ``val_rmse``; epoch records carry ``train_rmse`` and ``val_rmse`` instead of mIoU. Probe sweeps are not supported.

Segmentation knobs
------------------

All keys live under ``segmentation`` in run YAML or model presets.
Defaults are declared in :class:`~geo_eval_harness.config.schema.SegmentationConfig`.
Explicit run settings override preset defaults, including empty layer lists.

Head type
^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - ``head``
     - Description
   * - ``linear``
     - Per-layer BN + 1×1 conv → upsample.  Multi-layer fused with
       learned scalar weights.
   * - ``conv_block``
     - Per-layer 1×1 projection to ``hidden_dim`` → upsample + concat
       → 1×1 head.
   * - ``fpn``
     - FPN top-down pathway.  Layers must be coarse-to-fine.
   * - ``dpt``
     - Projection, resampling, and residual convolutional fusion of four layers.
   * - ``patch_linear``
     - LayerNorm followed by a linear classifier on patch features; supports probe sweeps.
   * - ``unet``
     - U-Net decoder over a feature pyramid, ending at the finest hooked map.
   * - ``upernet``
     - Pyramid pooling on the coarsest layer + FPN fusion.  Layers must be coarse-to-fine.

Training knobs
^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 22 18 60

   * - Option
     - Default
     - Description
   * - ``layers``
     - *(per model)*
     - Backbone layer names to hook, in coarse-to-fine order for all heads.
   * - ``neck``
     - ``none``
     - ``vit`` adds the ViT neck before a ``linear``, ``fpn``, ``upernet`` or ``unet`` head (four same-resolution layers, or one layer for a single-map pyramid); ``vit_fine`` takes the finest level from a fourth, finer layer.
   * - ``neck_norm``
     - ``layernorm``
     - Per-level LayerNorm before the ViT neck; ``none`` disables it.
   * - ``weight_decay``
     - ``0``
     - AdamW weight decay for every trainable parameter (head, neck, LoRA adapters).
   * - ``head_dropout``
     - ``0``
     - Channel dropout (``Dropout2d``) before the UPerNet classifier; UPerNet only.
   * - ``upsampler``
     - ``none``
     - ``anyup`` upsamples UPerNet's fused features to input resolution with frozen AnyUp before the classifier; ``head_dropout`` then applies after AnyUp.
   * - ``epochs``
     - ``10``
     - Training epochs for the probe head.
   * - ``early_stopping_patience``
     - ``null``
     - Stop once validation mIoU has not improved for this many epochs; ``null`` trains every epoch.
   * - ``learning_rate``
     - ``1e-3``
     - Initial learning rate (AdamW).
   * - ``scheduler``
     - ``cosine``
     - ``cosine`` (CosineAnnealingLR to 1e-6) or ``none`` (constant).
   * - ``ignore_index``
     - ``255``
     - Unlabeled mask value excluded by cross entropy and segmentation metrics. It must not be a class id (``0`` to ``num_classes - 1``).
   * - ``batch_size``
     - ``64``
     - Batch size when training the probe head on cached features.
   * - ``lora_rank``
     - ``null``
     - LoRA rank; ``null`` keeps the backbone frozen.
   * - ``lora_target_modules``
     - *(per model)*
     - Regular expression selecting the adapted backbone ``nn.Linear`` layers.
   * - ``lora_alpha``
     - ``16.0``
     - LoRA scaling numerator; updates are scaled by ``lora_alpha / lora_rank``.
   * - ``lora_last_blocks``
     - ``null``
     - Adapt only targets in the last ``k`` backbone blocks; ``null`` adapts every match.
   * - ``backbone_learning_rate``
     - ``null``
     - Learning rate for LoRA adapters or the fully fine-tuned backbone; required with either.
   * - ``full_finetune``
     - ``false``
     - Train every backbone weight (reference regime; norms and dropout stay in eval mode).
   * - ``feature_standardize``
     - ``false``
     - Z-score each feature channel with train-split statistics before the head (frozen only).
   * - ``sweep_learning_rates``
     - ``[]``
     - ``patch_linear`` only: train one probe per learning rate x ``sweep_weight_decays`` cell
       and keep the head with the best validation mIoU.
   * - ``sweep_weight_decays``
     - ``[0.0]``
     - AdamW weight decays of the probe sweep.

Feature caching
^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 25 18 57

   * - Option
     - Default
     - Description
   * - ``cache_features``
     - ``true``
     - Extract frozen backbone features once per split in float32 and cache one contiguous ``(N, C, H, W)`` tensor per layer (:class:`~geo_eval_harness.segmentation_probe.CachedFeaturesDataset`) for reuse across epochs.
   * - ``cache_dtype``
     - ``float16``
     - Storage dtype for cached features. ``float16`` uses half the memory of ``float32`` but can overflow when the features are converted for storage.
   * - ``amp``
     - ``fp16``
     - CUDA float16 autocast applies to the head and, without caching, the backbone. To run in float32, set ``amp: "off"`` and, if caching features, ``cache_dtype: float32``.

Common configuration
--------------------

All evaluation paths share these settings:

.. list-table::
   :header-rows: 1
   :widths: 25 18 57

   * - Setting
     - Default
     - Description
   * - ``runtime.seed``
     - ``0``
     - Random seed. PyTorch's global generator is seeded with it at the start of each dataset, so a result does not depend on the datasets evaluated before it. Bootstrap resampling, subsampling, and ``seed_from_run`` models draw from their own generators created from the same seed; NumPy's global generator is not seeded.
   * - ``runtime.device``
     - ``auto``
     - Current CUDA device, then MPS, then CPU, in order of preference.
   * - ``runtime.batch_size``
     - ``64``
     - Batch size for data loading.
   * - ``input.image_size``
     - ``224``
     - Resize input images (``null`` = preserve native size).
   * - ``input.interpolation``
     - ``bilinear``
     - Resize interpolation method.
   * - ``output.resume``
     - ``false``
     - Skip already-computed
       ``(dataset, method, model, …)`` combinations.

Resume mode and output schema
-----------------------------

With ``--resume`` or YAML ``output.resume: true``, the runner reads the output CSV and skips combinations with matching configuration hashes.  See :doc:`results-format` for
the full key, the column schema, and the atomic-append guarantee.
