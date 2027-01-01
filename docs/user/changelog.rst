Changelog
=========

Unreleased
----------

* KNN, linear, and few-shot rows report macro ``precision``, ``recall`` (balanced accuracy on single-label data), and ``f1``. Multilabel rows add ``micro_f1`` and ``macro_map``. ``evaluate_knn``, ``evaluate_logistic``, and ``evaluate_few_shot_episode`` return these scores as an extra last element.

* The ViT neck's max-pool level covers the last row and column of odd token grids such as CROMA's 15×15, ``lora_last_blocks`` counts a Clay or CROMA attention and feed-forward pair as one block, ``cache_dtype: float32`` features stay float32 under ``amp: fp16``, and segmentation training skips batches without labeled pixels. Resume hashes are unchanged, so delete the affected result rows to recompute them.

* Standalone ``profile`` JSON reports the fixed normalization policy that wrappers such as ImageStats and OlmoEarth apply.

* ``forestnet`` uses the clean rebuild of the Landsat-8 imagery and split-specific sample counts after deduplication. Re-download with ``geo-eval-harness download forestnet``. ``m-forestnet`` is unchanged.

* Segmentation datasets mark ignored pixels with ``255``. Remove ``segmentation.ignore_index`` from run YAML and omit ``ignore_index`` when constructing either segmentation solver. Pass ``backbone_lr`` and ``early_stopping_patience`` by keyword. Existing runs that used ``255`` keep the same resume hash.
* ``kuro_siwo`` has 3 classes, no water, permanent water and flood, and its no-data pixels are ignored in the loss and metrics.

* ``pastis`` has 19 classes, background and 18 crop types, and its void pixels (label 19) are ignored in the loss and metrics.

* The ranking explorer, the results explorer, and the workflow that regenerated them are removed. Model rankings are published on the `SatML leaderboard <https://research.taylorgeospatial.org/satml-leaderboard/>`__.

* ``--methods few_shot`` trains the linear probe on episodes of ``k`` training examples per class (``classification.few_shot``). Rows go to ``results/few_shot/<model name>.csv``.

* Runs with only few-shot episodes pending embed just the episodes' training samples and the test split on datasets that list their labels without reading images: the single-label GeoBench V1 sets, So2Sat and ForestNet from GeoBench V2, EuroSAT, EuroSAT-SAR, EuroSAT-L, RESISC45, UC Merced, AID, and Infra-Bench CLS.

* Classification runs read the training split in dataset order instead of shuffling it, so intrinsic-dimension subsamples of the training split and the batch timed by ``profile`` change.

* ``run --resume`` checks profile timing settings and ``intrinsic_dim.max_samples`` before reusing measurements. Since older profile, intrinsic-dimension, and feature-spectrum rows lack these settings in their hashes, the runner recomputes them once when requested, even with default settings. Matching classification scores remain reusable.

* ``dynamic_earthnet``, ``m-forestnet``, ``spacenet2``, and ``spacenet7`` declare ``wavelength_um`` for every optical band, so wavelength-aware models such as DOFA, Panopticon, and RAMEN use the sensor's band centers instead of Sentinel-2 fallbacks or rejecting the band.

* ``forestnet`` and ``m-forestnet`` use Landsat 8 OLI band centers, not the Sentinel-2 values inherited from GeoBench V2's band codes, so DOFA, Panopticon, and RAMEN see blue, red, and SWIR 2 at 0.482, 0.655, and 2.201 um.

* timm models move the first sensor's red/green/blue triplet to the front when several sensors carry one, so the pretrained RGB weights see Planet RGB on ``dynamic_earthnet`` ``all`` and aerial RGB, instead of its near-infrared/green/blue order, on ``treesatai`` ``all``.

* ``ramen_base`` adds AID, TreeSatAI, and m-pv4ger GSD overrides that keep their tiles within ``max_tokens``.

* The SSL4EO-S12 Sentinel-1 presets (DeCUR, SoftCon, and FG-MAE) set ``clip_sigma: 2.0``, so model normalization scales dB to ``[0, 1]`` over mean ± 2 std as in pretraining instead of applying torchgeo's z-score.

* ``torchgeo/croma_base_s1`` and ``torchgeo/croma_large_s1`` run CROMA's Sentinel-1 radar encoder on VV and VH through a new ``modality: sar`` option of ``TorchGeoCromaBench``.

* ``eurosat-sar`` and ``eurosat-sar-spatial`` add Sentinel-1 VV/VH land-use classification on the standard and longitude-based EuroSAT splits.

* ``kelp-same-coast``, ``kelp-new-coasts``, and ``kelp-new-coasts-naip`` add kelp canopy segmentation from three Sentinel-2 mosaics, trained on one coast and tested on its held-out blocks, on two other coasts against Kelpwatch, and on those coasts against hand labels on aerial photos.

* CrossEarth-SAR presets run segmentation in float32 (``amp: "off"``, ``cache_dtype: float32``), since LoRA training overflows float16 in the MoE blocks.

* ``clip/remoteclip_rn50`` defaults to ``pool: mean`` (2048-d averaged features) instead of the 1024-d attention-pooled projection.

* The base installation includes ``torchid>=0.7.0`` for intrinsic-dimension estimates, and the ``id`` extra is removed. Enable them with ``intrinsic_dim.enabled: true``.

* ``geo-eval-harness run`` defaults to ``--device auto``, preferring the current CUDA device, then MPS, then CPU.

* CoordBench, the ``coord`` command, the location-encoder presets (``mind``, ``sincos``, ``satclip``, ``geoclip``, ``climplicit``, ``sinr``), and the ``coordbench`` extra are removed; location-encoder evaluation lives in `neuralftw <https://github.com/taylor-geospatial/neuralftw>`__. Model presets no longer accept a ``track`` field.
* Inference profiling supports Apple GPUs with ``--device mps`` in ``profile``, ``flops``, and image runs.

* ``extract_features`` pools only tensor model outputs; models that return dictionaries are not supported.

* ``LogisticRegression`` drops its unused ``verbose`` argument.

* KNN uses exact brute-force search in PyTorch on CPU, CUDA, and MPS, so ``faissknn`` and FAISS are no longer installed. ``KNNClassifier`` drops its ``use_fp16`` and ``metric`` arguments and its ``multi_label`` property; neighbors are always found by Euclidean distance.

* RAMEN ViT-B (``ramen_base``) supports optical and Sentinel-1 dB classification and segmentation with resolution-aware token resampling and SHA-256-verified weights. See :doc:`models`.

* Landsat-Bench classification datasets ``eurosat-l``, ``eurosat-l-spatial``, ``bigearthnet-l``, and ``lc100-l`` provide seven Landsat 8 surface-reflectance bands.

* CLIP and SatMAE++ RGB model normalization stretches Sentinel-2 reflectance inputs (``so2sat``, ``m-so2sat``, ``burn_scars``) like DN inputs instead of passing dark, unstretched reflectance to the encoder.

* ``output.per_class_iou: true`` adds one ``IoU_class_<index>`` row per class next to each segmentation ``mIoU`` row.

* New torchgeo presets cover the Sentinel-1 and Sentinel-2 DeCUR, FG-MAE, CLOSP, GeoCLOSP, and SoftCon checkpoints, the Sentinel-2 SeCo-Eco checkpoint, and the Satlas multi-image multispectral checkpoints. The ViT presets use the new ``TorchGeoViTBench`` wrapper.

* ``flops`` chooses its default inputs from the model: Sentinel-1 checkpoints use VV and VH from Kuro Siwo, fixed multispectral checkpoints use all CloudSen12 bands, and RGB-only modalities use RGB. Segmentation uses the selected inputs unless ``--seg-band-configs`` is set.

0.5.0 (2026-11-23)
------------------

Package and configuration
^^^^^^^^^^^^^^^^^^^^^^^^^

* The distribution and CLI are renamed from ``torchgeo-bench`` to ``geo-eval-harness``, and the Python namespace from ``torchgeo_bench`` to ``geo_eval_harness``. Versions 0.1.0 to 0.4.0 are on PyPI as ``torchgeo-bench``.
* Commands take explicit flags and Pydantic-validated YAML, and model presets keep constructor options separate from input and evaluation settings. Model constructors raise ``TypeError`` for keyword arguments they do not name, so a misspelled ``model.kwargs`` entry fails instead of being ignored.
* ``--output-dir`` without ``--output`` writes beneath that directory even when the YAML sets ``output.file``.
* Image runs check ``intrinsic_dim`` settings when the configuration loads and reject unknown estimator names, ``max_samples`` below 2, and enabled estimators when ``torchid`` is not installed.
* Linux x86_64 installations use CUDA FAISS and other platforms use CPU FAISS. TerraTorch models need the separate source installation described in :doc:`installation`.
* The wheel and source distribution include the dataset geography records.

New models
^^^^^^^^^^

* Tessera V2 Nano, Small, Medium, and Large pixel students support Sentinel-2 snapshot classification, frozen segmentation, and LoRA. PASTIS supplies acquisition dates, and undated inputs use the configured fallback day of year (see :doc:`models` for accepted datasets).
* OlmoEarth v1, v1.1, v1.2, and v1.3 presets cover the supported encoder sizes and feature outputs.
* Clay v1 Base and Clay v1.5 Large presets provide mean-patch and CLS-token embeddings.
* THOR Tiny, Small, Base, and Large support classification and segmentation, with named band mapping and inputs prepared for each band's ground resolution.
* SMARTIES Base and Large support optical and SAR bands with sensor-specific projections and pretraining normalization.
* TerraFM supports dataset normalization and its model-native scaling with pretraining or dataset statistics.
* AnySat v1 Base supports classification, segmentation, and optional LoRA, with pinned code and weights and sensor-specific projectors.
* UniverSat supports segmentation and LoRA through ``universat_base_seg``, with pretrained weights pinned to a Hugging Face revision.
* EoS-FM combines 22 supervised specialists for classification and segmentation (see :doc:`models` for their pretraining overlap with benchmark datasets).
* ConvNeXt DINOv3 Tiny, Small, Base, and Large presets include segmentation layers and LoRA targets.

Model fixes
^^^^^^^^^^^

* timm ViT and DeiT models keep their pretrained final normalization when ``global_pool: avg`` averages the patch tokens. With ``global_pool: ""``, channels-last feature maps are averaged over their spatial axes, register tokens are left out of the patch average, and ``use_cls_token`` is rejected for backbones without a class token.
* CROMA reads the Sentinel-2 bands of datasets whose other sensors share band names with them, such as TreeSatAI. CROMA and Clay segmentation features are the outputs of the configured transformer blocks.
* ``torchgeo/resnet50_s2_all_moco`` uses all bands by default and feeds its 13 Sentinel-2 bands by name. It zero-fills B10 for L2A datasets and rejects band selections that lack any other band.
* Scale-MAE accepts ordered RGB bands under any recognized band name, such as Planet's ``r``, ``g``, ``b``. Its segmentation probes run at the constructed input size, and input sizes that are not multiples of 16 are rejected.
* SeCo ResNet model normalization converts RGB inputs to its 8-bit image scale, applies per-band quantiles, and standardizes with ImageNet statistics.
* torchgeo wrappers apply their model-native normalization out of place, so forwarding the same batch again gives the same features.
* OlmoEarth fills missing bands as upstream does for each version (v1 copies the nearest present band, and v1.1 and later set them to 0 after normalization). Its Sentinel-1 channels take only VV and VH backscatter bands, a sensor whose selected bands fill none of its channels is rejected, and SAR in an undeclared unit is normalized with dataset statistics.
* OlmoEarth and THOR encode resized tiles at their true ground size. OlmoEarth scales ``input_res`` by the resize factor, and THOR keeps each tile's native ground extent.
* TerraFM model normalization with pretraining statistics rejects Sentinel-1 bands that do not declare unit ``db`` or ``linear_power``.
* Prithvi-EO reads Landsat's NIR band as its narrow-NIR input, so ``m-forestnet`` and ``forestnet`` use all six pretrained bands.
* ImageStats computes its statistics from the raw inputs and records ``identity`` normalization whatever ``--normalization`` requests, so ``--resume`` matches its rows and the ranking explorer ranks them.
* OlmoEarth and SAM 3 weights download from pinned Hugging Face commits and are verified with SHA-256 before loading. Local SAM 3 and Clay v1.5 checkpoints are verified against the same digests.

Evaluation and results
^^^^^^^^^^^^^^^^^^^^^^

* CoordBench evaluates location encoders on random, spatial-block, and official holdouts with KNN and ridge-linear probes. It reads its benchmark tables and pretrained encoders from Hugging Face at pinned commits and checks the tables against packaged SHA-256 checksums. The ``mind`` preset reads ``taylor-geospatial/MIND``, and ``mind-small`` is removed because its weights are no longer published.
* The ``flops`` command measures backbone, decoder, and probe compute, and the ``profile`` command measures execution on a fixed dataset batch. FLOP counts include scaled dot-product attention on CPU and ``nn.MultiheadAttention`` and ``nn.TransformerEncoderLayer`` modules in evaluation mode.
* ``flops`` rows record ``measurement_variant``: ``catalog`` for a packaged preset without ``model.target`` or ``model.kwargs``, and ``custom`` otherwise.
* Segmentation supports frozen backbones, LoRA, and full fine-tuning, with configurable weight decay, head dropout, AMP, gradient checkpointing, and adapter block selection. ViT necks build feature pyramids for dense decoders, and UPerNet can use frozen AnyUp upsampling guided by RGB inputs.
* Segmentation evaluates the test split with the epoch that has the highest validation mIoU, and optional early stopping uses the same criterion. Patch-linear sweeps train one head per learning-rate and weight-decay pair and keep the best validation head and epoch.
* Segmentation reports Boundary IoU alongside mIoU and can write per-epoch training records to JSON Lines.
* Training skips batches with non-finite backbone features and fails an epoch when more than 5% of its batches are skipped. Evaluation rejects non-finite features and logits.
* Sample caches store preprocessed segmentation samples on disk, in host memory, or on the training device.
* Classification and frozen segmentation can standardize features with training-split statistics.
* Each dataset starts from ``runtime.seed``, so its result does not depend on the datasets evaluated before it in the same run.
* ``--matmul-precision`` (``runtime.matmul_precision``, default ``highest``) sets float32 matrix multiplication precision once per run.
* The ``config_hash`` of classification, profile, and intrinsic-dimension rows leaves out ``segmentation`` settings and covers ``runtime.matmul_precision`` only when it is not ``highest``, so segmentation-only changes and the default precision keep ``--resume`` matching stored rows.
* ``--resume`` matches OlmoEarth rows, which record ``model_native`` normalization whatever ``--normalization`` requests, so a relaunch skips finished OlmoEarth runs instead of recomputing them.
* Result rows record label counts and segmentation setup columns. ``load_results`` keeps a train-only linear probe separate from one refit on train plus validation.
* The ranking explorer separates adaptation, decoder, pyramid, input size, and training settings, ranks only the refit linear probes, and shows a model's recorded pooling under its name when it is not the patch mean. Native bands views allow incomplete dataset coverage.

Datasets
^^^^^^^^

* Infra-Bench CLS provides 13-class Sentinel-1/2 infrastructure classification with spatial splits.
* AID, NWPU-RESISC45, and UC Merced provide RGB scene classification with fixed splits and training-split statistics.
* PLANTEUR provides crop-type segmentation with monthly Sentinel-1/2 inputs and five leave-one-island-out folds.
* OpenEarthMap-SAR provides eight-class SAR segmentation, with optional ``vv`` and ``vh`` aliases for its single input band.
* GeoBench V1 supports collection and subset downloads with JSON metadata and verified archives. ``geo-eval-harness download`` accepts every registered dataset name, and a name that shares another dataset's files downloads that dataset.
* HOTOSM buildings and Open Cities use fixed training subsets of 5,000 tiles and 10,000 chips, respectively, and ``--partition full`` selects their complete training splits. A non-default ``--partition`` is an error for datasets without training partitions.
* CaFFe and ``bright-post-sar-rgb`` expose grayscale SAR as three identical channels for RGB models.
* PASTIS time series return ``(T, C, H, W)`` samples with every selected sensor on the channel axis.
* Multi-sensor GeoBench V2 datasets reject explicit band lists whose order the loader cannot return.
* Classification datasets declare class names in label-index order.

Dataset fixes
^^^^^^^^^^^^^

* BENV2 and So2Sat map their stored Sentinel-1 channels in VH, VV order.
* Dynamic EarthNet maps its stored Sentinel-2 channels in B02, B03, B04, B08, B05, B06, B07, B8A, B11, B12, B01, B09 order, and band selections need at least one Planet band.
* TreeSatAI maps its stored aerial channels in NIR, green, blue, red order, so ``bands: rgb`` selects the stored red, green, and blue channels.
* TreeSatAI returns its Sentinel-1 ``vv`` and ``vh`` bands in dB, decoded from the stored ``uint16`` values, with no-data pixels set to the channel's mean over the sample's valid pixels.
* PASTIS declares its ascending and descending Sentinel-1 bands in dB, including the VV/VH ratio channels (VV minus VH in dB), so SMARTIES accepts one orbit's VV and VH under ``--normalization model``.
* ``forestnet`` declares the Landsat-8 bands of ``m-forestnet`` (``blue``, ``green``, ``red``, ``nir``, ``swir_1``, ``swir_2``), because GeoBench V2 repackages the same chips and split.
* Burn Scars has two classes, background and burn scar, and its no-data pixels are ignored in the loss and metrics.
* SpaceNet2 and SpaceNet7 use binary building masks.
