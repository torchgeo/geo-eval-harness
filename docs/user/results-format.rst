Results format
==============

All evaluation runs append rows to CSV files under ``results/`` (or ``--output-dir``). Image-benchmark rows are flattened :class:`~geo_eval_harness.results.EvaluationResult` records describing a single ``(dataset, method, model, config)`` measurement, split by *kind* across per-model files keyed by ``<model name>.csv``, alongside a command-level file for compute cost:

.. list-table::
   :header-rows: 1
   :widths: 30 22 48

   * - Path
     - Row ``method``\ s / schema
     - Contents
   * - ``results/models/``
     - ``knn5``, ``linear``, ``seg-*`` (including ``-std`` and ``-sweep<n>`` variants)
     - Classification and segmentation metrics — appended on each metrics run.
   * - ``results/profiles/``
     - ``profile``
     - Throughput, latency, and parameter count for each model and classification dataset.
   * - ``results/intrinsic_dim/``
     - ``intrinsic_dim``
     - Intrinsic-dimension and feature-spectrum estimates for each model, classification dataset, and selected split.
   * - ``results/few_shot/``
     - ``linear-fewshot`` (and ``-std``)
     - Few-shot linear probe episodes, one row each.
   * - ``results/compute_cost.csv`` (and ``compute_cost.md``, ``compute_cost_coverage.csv``, ``compute_cost_provenance.json``)
     - Compute-cost schema
     - Per-sample GFLOPs, parameter counts, and timing from ``geo-eval-harness flops``, plus curated sweep notes, coverage, and provenance.

``run`` writes ``profile`` and ``intrinsic_dim`` rows only for classification datasets and only when the corresponding pass is enabled. The standalone ``profile`` command writes JSON instead.

Sample rows
-----------

These illustrative rows show selected columns; they are not benchmark measurements.

.. code-block:: text

   dataset,method,metric_name,metric_value,ci_lower,ci_upper,feature_dim,best_c,n_train,n_val,n_test,seed,model,name,normalization,image_size,interpolation,partition,bands,num_classes
   eurosat-spatial,knn5,accuracy,0.823,0.801,0.846,512,,16200,5400,5400,0,geo_eval_harness.models.RCFBench,rcf,bandspec_zscore,224,bilinear,default,rgb,10
   eurosat-spatial,linear,accuracy,0.857,0.835,0.878,512,0.1,16200,5400,5400,0,geo_eval_harness.models.RCFBench,rcf,bandspec_zscore,224,bilinear,default,rgb,10
   flair2,seg-upernet,mIoU,0.623,0.611,0.635,3840,,4049,1022,3022,0,geo_eval_harness.models.TimmPatchBenchModel,resnet50,bandspec_zscore,224,bilinear,default,rgb,13

Datasets return raw tensors, and each model wrapper handles normalization before or inside its forward pass according to ``input.normalization`` or its own fixed preprocessing. The CSV ``normalization`` column records the internal strategy name from :ref:`input-normalization` (``bandspec_zscore``, ``model_native``, ``minmax``, ``minmax_zscore``, or ``identity``), or the wrapper's ``fixed_normalization`` label when one is declared. One exception to note is :class:`~geo_eval_harness.models.TimmPatchBenchModel`: setting ``model.kwargs.input_normalization`` to ``imagenet``, ``timm_default``, or ``none`` overrides the transform that runs without changing this recorded column.

Method values
-------------

============================= ==================================================================================
``method``                    Meaning
============================= ==================================================================================
``knn5`` / ``knn5-std``       KNN-5 classification (multilabel KNN for multi-hot labels); ``-std`` is appended
                              when ``classification.feature_standardize`` is enabled. -> ``results/models/``
``linear`` / ``linear-std``   L-BFGS logistic regression with C-sweep on the validation set; ``-std`` is appended
                              when ``classification.feature_standardize`` is enabled. -> ``results/models/``
``linear-fewshot``            Linear probe on one few-shot episode; ``-std`` as for ``linear``. -> ``results/few_shot/``
``intrinsic_dim``             Intrinsic-dimension estimates and centered feature-spectrum diagnostics on extracted embeddings.
                              Enable both with ``intrinsic_dim.enabled: true`` or set ``estimators: []`` for
                              spectrum-only output. -> ``results/intrinsic_dim/``
``profile``                   Optional throughput/latency/param-count measurement (requires
                              YAML ``profile: {enabled: true}``). -> ``results/profiles/``
``seg-<head>``                Segmentation probe with the configured head (``linear`` / ``conv_block`` /
                              ``fpn`` / ``dpt`` / ``patch_linear`` / ``upernet`` / ``unet``); the rest of
                              the setup is in the setup columns. Append ``-std`` when
                              ``segmentation.feature_standardize`` is enabled, and ``-sweep<n>`` for an
                              ``n``-cell ``patch_linear`` learning-rate/weight-decay probe sweep (for example
                              ``seg-patch_linear-sweep<n>`` or ``seg-patch_linear-std-sweep<n>``).
                              -> ``results/models/``
``seg-linear-lbfgs``          Frozen affine probe on one map. ``seg-linear-lbfgs-fused`` uses multiple maps.
============================= ==================================================================================

CSV schema
----------

====================== ============================================================
Column                 Description
====================== ============================================================
``dataset``            Dataset CLI name (e.g. ``eurosat-spatial``).
``method``             Probe or measurement name; see `Method values`_.
``metric_name``        Primary metric (``accuracy``, ``micro_mAP``, ``mIoU``, ``id_<estimator>_<split>`` for intrinsic-dimension rows, ``spectrum_<metric>_<split>`` for feature-spectrum rows, ``IoU_class_<index>`` for per-class IoU rows, or the measurement name on ``profile`` rows, such as ``gflops``).
``metric_value``       Point estimate.
``ci_lower``           Bootstrap CI lower bound (0.0 when not applicable; NaN on ``IoU_class_<index>`` rows).
``ci_upper``           Bootstrap CI upper bound (0.0 when not applicable; NaN on ``IoU_class_<index>`` rows).
``feature_dim``        Embedding dimension produced by the backbone.
``best_c``             Selected classification ``C`` or reciprocal of the L2
                       penalty selected for L-BFGS segmentation.
``best_lr``            Learning rate for AdamW segmentation.
``best_batch_size``    Training batch size for AdamW segmentation.
``n_train``            Train-split sample count; the episode size for ``linear-fewshot`` rows.
``n_val``              Validation-split sample count; 0 for ``linear-fewshot`` rows, which use none.
``n_test``             Test-split sample count.
``seed``               RNG seed used for the run.
``model``              Fully-qualified class from the resolved preset's ``target``.
``name``               Human-readable model name from the resolved preset.
``normalization``      Recorded normalization strategy (internal name from :ref:`input-normalization`, or ``fixed_normalization`` when a wrapper declares one). For :class:`~geo_eval_harness.models.TimmPatchBenchModel`, setting ``model.kwargs.input_normalization`` to ``imagenet``, ``timm_default``, or ``none`` bypasses shared preprocessing without changing this column.
``image_size``         Input resize size (``None`` if no resizing).
``interpolation``      Resize interpolation mode.
``partition``          Dataset training partition, such as ``default`` or ``full``.
``bands``              ``rgb`` / ``all`` / a comma-joined list in ``input.bands`` order.
``num_classes``        Dataset label count. It is also part of the resume key so
                       label-schema changes cannot reuse stale rows.
``config_hash``        SHA-256 fingerprint of the resolved model, preprocessing,
                       and evaluation settings used by ``--resume``.
``c_range_start``      ``classification.linear.c_log10_start``.
``c_range_stop``       ``classification.linear.c_log10_stop``.
``c_range_num``        ``classification.linear.c_count``.
``merge_val``          Whether ``train+val`` was merged before final logistic fit.
``bootstrap``          Number of bootstrap resamples used for CIs.
``res``                Ground resolution in meters when recorded by the model
                       (for example Scale-MAE); empty otherwise.
``pool``               Token pooling mode when recorded by the model (for example
                       ``mean``, ``cls``, or ``both``); empty otherwise.
``fw_iou``             Frequency-weighted IoU (segmentation only).
``precision``          Macro precision (segmentation only).
``recall``             Macro recall (segmentation only).
``f1``                 Macro F1 (segmentation only).
``ece``                Expected calibration error (classification only).
``rms_ce``             Root-mean-square calibration error (classification only).
``mce``                Maximum calibration error (classification only).
``ece_ts``             Post-temperature-scaling ECE (linear probe with ``temp_scale``).
``rms_ce_ts``          Post-temperature-scaling RMS calibration error (linear probe with ``temp_scale``).
``mce_ts``             Post-temperature-scaling MCE (linear probe with ``temp_scale``).
``temperature``        Fitted temperature-scaling scalar (linear probe with ``temp_scale``).
``calibration_n_bins`` Number of histogram bins used for calibration metrics.
====================== ============================================================

Few-shot rows add ``shots`` (examples per class) and ``episode_seed``, both part of their resume key.

Segmentation rows also include ``boundary_iou`` (mean Boundary IoU), ``boundary_iou_width`` (the boundary tolerance in pixels, rounded from 2% of the image diagonal) and ``best_val_miou``. AdamW rows record the restored epoch in ``best_val_epoch`` (see :ref:`segmentation-model-selection`).

For L-BFGS segmentation, ``sampled_pixels`` is the number of training pixels used, while ``lbfgs_pixels`` and ``lbfgs_feature_memory_mib`` are the requested limits. ``encoder_batch_size`` controls feature extraction. ``lbfgs_max_iter`` limits the iterations per penalty and ``lbfgs_l2`` lists the penalties in validation order. The classification ``c_range_*`` fields and AdamW epoch settings stay empty.

.. _segmentation-setup-columns:

Segmentation setup columns
~~~~~~~~~~~~~~~~~~~~~~~~~~

The method names above identify each probe. The rest of the training setup is
recorded in the setup columns below, which follow ``pool`` in the CSV.
``geo_eval_harness.results.segmentation_setup_columns`` maps a resolved
``segmentation`` config to them. Every cell is text: whole numbers are written as integers
(``20``, ``16``, ``0``), other numbers in Python's shortest round-trip form (``0.001``,
``1e-05``). Off-values of settings that apply are written explicitly (``none``, ``0``); an empty
cell means the column does not apply to the row. Classification rows leave all of them empty.

============================ ==========================================================
Column                       Value on a segmentation row
============================ ==========================================================
``adaptation``               ``frozen``, ``lora`` (``lora_rank`` set) or ``full``
                             (``full_finetune``).
``decoder``                  ``segmentation.head`` (``upernet``, ``unet``, ...).
``neck``                     ``segmentation.neck`` (``none``, ``vit``, or ``vit_fine``).
``upsampler``                ``segmentation.upsampler`` (``none`` or ``anyup``).
``epochs``                   ``segmentation.epochs``, the configured maximum.
``head_lr``                  ``segmentation.learning_rate``.
``backbone_lr``              ``segmentation.backbone_learning_rate``; empty when
                             ``adaptation`` is ``frozen``.
``weight_decay``             ``segmentation.weight_decay``.
``head_dropout``             ``segmentation.head_dropout``.
``lora_rank``                ``segmentation.lora_rank``; empty unless LoRA.
``lora_alpha``               ``segmentation.lora_alpha``; empty unless LoRA.
``lora_last_blocks``         ``segmentation.lora_last_blocks``; empty unless LoRA
                             is restricted to the last blocks.
``class_weights``            ``none`` (no class weighting).
``selection_metric``         ``val_miou`` selects the AdamW epoch or L-BFGS penalty.
``early_stopping_patience``  ``segmentation.early_stopping_patience``; empty when off.
============================ ==========================================================

The setup columns join the de-duplication key of ``geo_eval_harness.results.load_results``. For L-BFGS segmentation, the key also includes ``config_hash`` to distinguish sampling and solver settings. Numeric setup columns compare by value (``1e-3`` equals ``0.001``). Linear-probe rows with ``merge_val`` false also remain distinct from rows refit on train plus validation. Resume uses the configuration hash.

.. _segmentation-per-class-iou:

Per-class segmentation IoU
--------------------------

Set ``output.per_class_iou`` to add one row per class next to each segmentation ``mIoU`` row, with ``metric_name`` ``IoU_class_<index>``. The values use the same test predictions as ``mIoU`` and exclude ``ignore_index`` pixels. A class absent from the test labels and never predicted gets NaN and is left out of ``mIoU``, so the non-NaN values average to ``mIoU``; a class absent from the labels but predicted gets 0. The option is output only, so it does not change ``config_hash``; enabling it later does not add per-class rows to runs that ``--resume`` skips.

.. _segmentation-epoch-metrics:

Per-epoch segmentation metrics
------------------------------

Set ``output.epoch_metrics`` to a JSON Lines path to record AdamW segmentation training curves. Lines are appended, and parent directories are created. The file is output only, so it does not change ``config_hash`` or resume.

Each epoch appends one ``"event": "epoch"`` line as soon as it completes, so a failed run keeps the epochs it finished. A completed fit then appends one ``"event": "selected"`` line. Every line carries ``run_id`` (unique per fit), ``timestamp`` (UTC), and the result fields ``dataset``, ``name``, ``method``, ``bands``, ``partition``, ``image_size``, ``seed``, and ``config_hash``.

To match training curves to test scores, filter the CSV to ``metric_name == "mIoU"`` to exclude per-class rows, then join on ``dataset``, ``config_hash``, and ``method``. Include ``dataset`` because different datasets can share the same configuration hash. If you repeat a fit with the same settings, ``run_id`` distinguishes the curves in the JSON Lines file, but the CSV omits it, so you cannot always match each curve to a unique result row.

====================== ============================================================
Epoch field            Description
====================== ============================================================
``epoch``              Epoch number, starting from one.
``train_loss``         Sample-weighted mean training loss over the epoch's steps.
``val_loss``           Validation loss: the criterion's mean over the whole split.
``val_miou``           Validation dataset-level macro mIoU.
``head_lr``            Head learning rate used during the epoch.
``backbone_lr``        Trainable backbone learning rate; ``null`` for a frozen backbone.
``train_steps``        Optimizer steps taken.
``skipped_batches``    Training batches smaller than the head minimum.
``nonfinite_batches``  Training batches skipped before the head because the backbone
                       features were not finite (for example a float16 overflow).
``epoch_seconds``      Wall time for training and validation.
``peak_gpu_mem_mb``    Peak allocated CUDA memory in MiB; ``null`` off CUDA.
``train_miou``         Macro mIoU of training-mode predictions accumulated over the
                       epoch's steps (no extra pass; weights change during the epoch).
====================== ============================================================

The ``selected`` line records ``best_epoch`` and ``best_val_miou``, matching the result row. Non-finite values are written as ``NaN`` or ``Infinity``, which Python's ``json`` module and pandas read.

Atomic appends
--------------

Rows are appended via :func:`~geo_eval_harness.results.append_rows_atomic`, which uses ``filelock.FileLock`` on Linux, macOS, and Windows. Parallel jobs can append to the same output file.

Resume mode
-----------

With ``--resume`` or YAML ``output: {resume: true}``, the runner reads existing CSVs and
skips any combination that already has a matching row.  Since profile,
intrinsic-dim, and few-shot rows may live in their own files (see above), resume reads
all four files -- ``results/models/<name>.csv``,
``results/profiles/<name>.csv``, ``results/intrinsic_dim/<name>.csv``, and
``results/few_shot/<name>.csv`` -- and unions their completed-metric keys.  The resume key is:

.. code-block:: python

   (dataset, method, model, name, normalization, image_size, interpolation,
    partition, bands, num_classes, res, pool, config_hash)

Resume checks each method separately, so ``--methods linear`` never requires a KNN row. For ``profile`` and ``intrinsic_dim``, resume also checks which metrics are present. For example, adding a split requests its missing estimates without repeating estimates for completed splits.

The hash excludes both optional measurement sections. Changing ``profile.n_measure`` or ``intrinsic_dim.max_samples`` leaves the metric names and hash unchanged, so ``--resume`` can reuse measurements made with the old settings. Use a fresh ``--output-dir`` to keep the measurements separate, or ``--no-resume`` to repeat all requested work and append the results.

Resume requires an exact ``config_hash`` match. The hash covers the resolved model, preprocessing, and evaluation settings plus ``runtime.seed`` and ``runtime.batch_size``, since batch size can change floating-point results, and ``runtime.matmul_precision`` when it is not ``highest``. It excludes the device index, ``classification.knn_device`` and ``runtime.workers``. L-BFGS segmentation includes the device type because the random pixel sample can differ between CPU and CUDA. Use ``--no-resume`` or a separate output file to remeasure performance.

Classification, profile and intrinsic-dimension hashes exclude ``segmentation``. AdamW segmentation hashes cover both the ``classification`` and ``segmentation`` sections and include the validation selection rule described in :ref:`segmentation-model-selection`. L-BFGS hashes the sampling procedure, probe settings and bootstrap count, so changing the AdamW schedule or the classification penalty grid does not invalidate an L-BFGS fit.
