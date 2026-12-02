Time-series segmentation
========================

A run with a ``temporal`` section evaluates a frozen encoder on time-series segmentation datasets and on dense regression datasets such as BioMassters (see :ref:`temporal-regression`). Each acquisition series is reduced to an input configuration, encoded once, and stored on disk. A temporal aggregator and an embedding decoder are then trained on the stored embeddings, so runs that differ only in the head reuse the same embeddings without loading the model.

.. code-block:: console

   $ geo-eval-harness run --config docs/examples/temporal-run.yaml --dry-run
   $ geo-eval-harness run --config docs/examples/temporal-run.yaml --resume

Download the :download:`example configuration </examples/temporal-run.yaml>`.

Datasets
--------

``pastis``
   Every Sentinel-2 acquisition of each patch (September 2018 to November 2019) with its date. Sentinel-1 bands are aligned to the Sentinel-2 dates by nearest acquisition, or set the schedule when no Sentinel-2 band is selected. Class 19 (unannotated parcels) is void. The only dataset with cloud masks.
``planteur`` and the ``planteur_loio_*`` folds
   The twelve 2019 monthly mosaics, all valid. The mosaics carry no acquisition dates, so each frame is dated to the middle of its month. Void label 255 is outside the class range and is dropped by ``segmentation.ignore_index``.
``kuro_siwo``
   The two pre-event and the post-event SAR acquisitions, with the DEM repeated on every frame when selected. The release dates only the flood event, so the frames carry day of year 1, 2, and 3 and the event's year; calendar input configurations fold all three into January. Class 0 (no data) is void.

``even`` with ``steps`` equal to ``input.time_steps`` selects the frames of image runs with ``time_steps`` on PASTIS (Sentinel-2 channels) and PLANTEUR. On Kuro Siwo the last frame equals the image runs' post-event sample.

Axes
----

The ``temporal`` section holds the evaluation axes. Head training reuses ``learning_rate``, ``weight_decay``, ``epochs``, ``batch_size``, ``scheduler``, ``ignore_index``, ``cache_dtype``, and ``amp`` from the ``segmentation`` section.

``input_config``
   How each raw series is reduced before encoding: ``every_acquisition``; ``monthly``, ``quarterly``, or ``annual`` per-pixel means of the valid observations in each calendar period, with all years folded onto one calendar year; ``single_date``, the date with the most valid pixels; or ``even`` with ``steps`` evenly spaced dates, which matches the frames of ``input.time_steps`` for the Sentinel-2 schedule.
``cloud_mask``
   Mask cloudy pixels before compositing. PASTIS reads per-patch Sentinel-2 scene-classification masks from ``data/pastis_scl``, which ``scripts/pastis_cloud_masks.py`` creates; the run fails if a patch has none. The mask needs Sentinel-2 bands and invalidates every channel of a masked pixel in that frame, Sentinel-1 channels included, although radar is unaffected by clouds. Calendar composites therefore average every channel of a pixel over its unmasked frames only. Native encoders also receive the mask, and TESSERA applies it to its optical branch only.
``encoder_mode``
   ``per_frame`` encodes every valid frame as an image and hooks the first (deepest) entry of ``segmentation.layers``, so any image backbone works. ``native`` passes the whole series to a model that declares series support (TESSERA, OlmoEarth with a ``patch_tokens`` preset, ``raw_bands``).
``aggregator`` and ``positional_encoding``
   Reduce per-frame embeddings to one map: ``mean``, ``max``, ``mean_max``, ``mean_std``, ``mean_mlp``, ``concat_linear``, ``concat_mlp``, ``attn_pool``, ``ltae``, ``temporal_transformer``, ``temporal_conv1d``, or the parameter-free ``stack``. Positional encodings are ``none``, ``seq_index``, or ``sinusoidal_doy``; order-free aggregators accept ``none`` only. Encoders that fuse time themselves (TESSERA) produce one map per series and need ``aggregator: none``; this is checked once the embeddings are stored.
``decoder`` and ``decoder_widths``
   ``unet`` (one level per width), ``linear``, or ``patch_linear``.
``label_ratio``
   Fraction of training samples kept, drawn with ``runtime.seed``. Smaller ratios select subsets of larger ones for the same seed.
``warmup_epochs``, ``grad_clip_norm``, ``augment_dihedral``
   Linear learning-rate warm-up epochs, global gradient-norm clipping, and a random flip and quarter rotation per training batch (features must lie on the label grid).
``train_steps`` and ``val_every_steps``
   A step budget: train for ``train_steps`` optimizer steps instead of ``segmentation.epochs`` epochs, so every label ratio gets the same number of updates. Batches are cut from consecutive shuffled passes over the training subset, drawn with ``runtime.seed``, and a batch may span two passes; with fewer samples than ``segmentation.batch_size``, every batch is the whole subset in a new order. The learning-rate schedule runs over steps, a warm-up is not allowed, and validation runs every ``val_every_steps`` steps (default 100, at most ``train_steps``) and after the last step. Unset, the head trains for ``segmentation.epochs`` epochs.
``embedding_dir``
   Root of the embedding stores. It selects a location only and is not part of the result identity.
``preload``
   ``auto`` (default) copies the training and validation embeddings onto a CUDA device once when they fit in half of its free memory and draws batches there; otherwise, and with ``none``, every batch is read from the store. Both give identical results, so it is not part of the result identity.

Protocol
--------

For each dataset the run loads the train, validation, and test series, composites them, and resizes frames and labels to ``input.image_size`` when it is set. It then encodes all three splits into a store keyed by the model, its kwargs and normalization, the bands, the image size and interpolation, the dataset and training partition, the input configuration, the cloud mask, the encoder mode, the hooked layer, and ``segmentation.cache_dtype``. A store that already holds every split is reused without building the model.

The training subset of ``label_ratio`` is recorded as ``label_subsets/<dataset>_r<ratio>_s<seed>.txt`` beside the results CSV. The head trains with AdamW and cross-entropy, is validated after every epoch (or every ``val_every_steps`` steps under a step budget) with the pooled mIoU of the whole validation split, and is restored to its best validation; ties keep the earliest.

The headline is the pooled test mIoU: per-sample confusion matrices are summed before computing IoU, and classes with an empty union are left out. A dataset's void class (PASTIS class 19, unannotated parcels) replaces ``segmentation.ignore_index`` in the loss and is left out of the class average, while background (PASTIS class 0) is scored. The confidence interval bootstraps test samples.

Results and resume
------------------

Rows go to ``<output root>/temporal/<model name>.csv`` with method ``seg-temporal`` (``reg-temporal`` for regression, see :ref:`temporal-regression`). Besides the segmentation setup columns, each row records ``input_config``, ``temporal_steps``, ``cloud_mask``, ``encoder_mode``, ``aggregator``, ``positional_encoding``, ``decoder_widths``, ``label_ratio``, and ``train_steps``; ``decoder`` holds the temporal decoder. Under a step budget ``epochs`` is empty and ``best_val_epoch`` holds the optimizer step of the restored weights. Each row has an ``.npz`` sidecar in ``<output root>/temporal/<model name>/`` with the pooled test confusion matrix and every test sample's mIoU, whose mean is the per-sample mIoU. With ``output.epoch_metrics`` set, the training loss and validation mIoU of every epoch are appended there. Under a step budget there is one line per validation: ``epoch`` counts validations, ``step`` holds the optimizer steps completed, ``train_loss`` averages the steps since the previous validation, and ``lr`` is the rate of the last of them; the ``selected`` line also carries the restored ``step``.

The row's ``config_hash`` covers the segmentation hash and every ``temporal`` setting except ``embedding_dir`` and ``preload``. ``train_steps`` and ``val_every_steps`` count only when ``train_steps`` is set, and a step budget leaves ``segmentation.epochs`` out of the hash. ``--resume`` skips a dataset whose row (``mIoU``, or ``RMSE`` for regression) with the same hash is stored, and recomputes it when any axis or the seed changes.

.. _temporal-regression:

Dense regression
----------------

Regression datasets predict one value per pixel. The ``biomassters`` wrapper (``geo_eval_harness.datasets.biomassters``) reads above-ground biomass (Mg/ha) of the official BioMassters release from ``data/biomassters``: per chip, twelve monthly Sentinel-2 and Sentinel-1 rasters from September to August and a 256 x 256 biomass target. A month is a valid frame only if every selected satellite has data for it, so with Sentinel-1 and Sentinel-2 bands selected, a month without Sentinel-2 data also drops its Sentinel-1 acquisition; frames carry the middle day of their month and no year. The Sentinel-2 cloud probability band is never an input channel; with ``cloud_mask``, pixels whose cloud probability exceeds 40 % or that have no data are masked. Validation is a fixed 10 % of the official training chips, drawn with a seed-0 permutation and recorded in ``data/biomassters/val_indices_seed0.txt`` on first use; the official test chips are the test split. The wrapper is outside the dataset registry, so runs cannot select it by name and ``geo-eval-harness download`` cannot fetch the release; its band statistics are placeholders until they are computed on the training split.

The head uses a one-channel decoder whose output is standardized with the mean and standard deviation of the training targets. It trains with the mean squared error over valid target pixels (no-data pixels are NaN and excluded) and is restored to the epoch with the lowest validation RMSE. The test split yields two rows with method ``reg-temporal``: ``RMSE``, the RMSE of each chip over its valid pixels averaged over chips (the headline, every chip weighing the same), and ``RMSE_pooled`` over all valid test pixels. Their ``selection_metric`` is ``val_rmse`` and ``best_val_miou`` is empty. Both rows have the same sidecar with every test chip's RMSE and its valid pixel count. With ``output.epoch_metrics`` set, every epoch's ``val_rmse`` and the selected ``best_val_rmse`` are appended there. Embedding stores keep the targets as float32 with NaN for no data.

From-scratch baseline
---------------------

The ``raw_bands`` model encodes each frame as its bands, scaled by fixed per-band constants (Sentinel-2 digital numbers divided by 10000, SAR decibels mapped from -25 to 0 dB onto 0 to 1), plus one validity channel. Used with ``encoder_mode: native`` and ``aggregator: stack``, it trains the same decoder directly on the composited bands:

.. code-block:: yaml

   model:
     name: raw_bands
   datasets: [pastis]
   input:
     bands: [b02, b03, b04, b05, b06, b07, b08, b8a, b11, b12]
   temporal:
     input_config: monthly
     encoder_mode: native
     aggregator: stack

``--dry-run`` checks that each dataset provides series, that the aggregator and decoder exist, and, for ``native`` mode, that the model declares series support. That last check imports the model class but loads no weights.
