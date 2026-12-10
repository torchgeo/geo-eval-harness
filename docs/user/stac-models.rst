STAC model definitions
======================

The optional ``mlm`` extra exposes reviewed model annotations through the `STAC Machine Learning Model extension <https://github.com/stac-extensions/mlm>`__. Install it with ``uv sync --extra mlm`` or ``pip install 'geo-eval-harness[mlm]'``. Ordinary benchmark commands do not import ``stac_model``.

The initial definitions cover ``rcf``, ``timm/resnet50``, ``torchgeo/resnet18_s2rgb_moco``, ``torchgeo/resnet50_s1_all_decur``, ``torchgeo/dofa_base``, and the ``terratorch/terramind_v1_base``, ``terratorch/terramind_v1_base_rgb``, and ``terratorch/terramind_v1_base_s1`` presets. Issue `#1076 <https://github.com/torchgeo/geo-eval-harness/issues/1076>`__ does not enumerate a model subset. These examples exercise random, optical, radar, wavelength-conditioned, and modality-selecting encoders. Copernicus-FM, discussed in `torchgeo/torchgeo#2880 <https://github.com/torchgeo/torchgeo/issues/2880>`__, has no harness preset and is not represented as an available model.

Resolve a definition
--------------------

The ``mlm`` section is embedded alongside each preset's constructor and evaluation settings. It is not a constructor kwarg and does not change benchmark or resume behavior. ``model_to_stac`` combines that annotation with the ordinary unset-aware run resolver and ordered ``BandSpec`` metadata. It does not construct an encoder, load weights, or open dataset samples.

.. code-block:: python

   from stac_model.schema import MLModelExtension, MLModelProperties

   from geo_eval_harness.config.run import RunConfig
   from geo_eval_harness.config.schema import InputConfig, ModelConfig
   from geo_eval_harness.mlm import list_mlm_models, model_to_stac

   config = RunConfig(
       model=ModelConfig(name="torchgeo/resnet50_s1_all_decur"),
       datasets=["eurosat-sar"],
       input=InputConfig(bands="all", normalization="model"),
   )
   item = model_to_stac(config, "eurosat-sar")
   metadata = MLModelProperties.model_validate(item.properties)
   extension = MLModelExtension.ext(item)
   assert metadata.input[0].input.shape == [-1, 2, 224, 224]
   assert item.properties["geo-eval:conditioning"]["checkpoint_bands"] == ["VV", "VH"]
   assert extension.properties["mlm:name"] == metadata.name
   assert config.model.name in list_mlm_models()

STAC Items describe the configured **feature extractor**, not a trained downstream probe. Their public entrypoint is the configured wrapper's ``forward_patch_features`` method. It accepts raw float32 dataset values after the run's external spatial resize and produces a pooled feature vector. The wrapper performs the recorded scaling, channel mapping, internal resizing, and pooling itself. ``value_scaling`` and preprocessing expressions describe these embedded operations. They must not be applied a second time before calling the public entrypoint. A preprocessing expression identifies a bound method on the configured model, not an independently callable free function.

The model Asset describes Python source, with ``mlm:model``, ``mlm:source_code``, and ``code`` roles. The preset Asset supplies its construction settings. TorchGeo checkpoints are resolved from the weights enum, without downloading them, and have ``mlm:model`` and ``mlm:weights`` roles with ``mlm:artifact_type = torch.save``. Neither the Python source nor the original checkpoint alone is a standalone exported harness model.

By default, source Assets refer to upstream ``main``. Pass ``source_root="https://raw.githubusercontent.com/crim-ca/geo-eval-harness/<commit>"`` to identify the proposed implementation at an immutable revision. Mutable timm defaults and TerraTorch registry resolution are not represented as pinned checkpoint artifacts. Item IDs distinguish effective input settings and seeded constructor settings. They are catalog identifiers, not replacements for the benchmark's resume hashes.

Demonstrations
--------------

Run the checked-in example from the repository root:

.. code-block:: bash

   python docs/examples/stac_models.py /tmp/geo-eval-mlm
   python docs/examples/stac_models.py /tmp/geo-eval-mlm --package-rcf --validate-online

Both commands resolve all eight definitions and write a linked STAC Catalog. The first requires no dataset or checkpoint downloads. ``--validate-online`` retrieves the declared STAC and extension JSON Schemas and validates every Item, in addition to the Pydantic MLM validation. An optional ``--source-root`` argument selects a fork revision for source Assets.

``--package-rcf`` constructs the seeded Gaussian RCF preset, runs a synthetic float32 batch at 16 by 16 pixels, checks the declared feature size, and uses ``stac_model.torch.export.save`` to embed the model and validated MLM properties in ``rcf.pt2``. It reloads the archive with PyTorch, validates the recovered ``mlm-metadata`` entry with ``MLModelProperties``, compares the metadata, and checks that inference matches. The ``mlm`` extra requires PyTorch 2.8 or later for this archive API. The export contains the wrapper's preprocessing, so no separate transforms module is applied. The parameter count and framework version are measured only for this instantiated model. RCF's random filters are buffers, so its PyTorch parameter count is zero.

The example is intentionally not an automatic checkpoint downloader or a general PT2 exporter for every encoder. TerraTorch is unnecessary for catalog generation. Actually constructing its encoders still requires the separate installation described in :doc:`installation`.

Mapping decisions and deductions
--------------------------------

The definitions follow `MLM best practices <https://github.com/stac-extensions/mlm/blob/main/best-practices.md>`__. Important mappings are not explicit one-to-one fields in model presets:

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Field
     - Evidence and interpretation
   * - Input dimensions
     - ``BandSpec`` selection gives channel count and order. The resolved ``input.image_size`` gives the wrapper's incoming grid, not a universal pretraining constraint. ``-1`` denotes an unspecified batch or native spatial size. Backbone resize settings remain in the recorded constructor kwargs.
   * - Output dimensions
     - ``BenchModel.forward_patch_features`` returns ``(batch, features)``. RCF's 512 features come from two rectified halves of its 256-filter bank with mean pooling. Headless ResNet-18 and ResNet-50 yield 512 and 2048 features. DOFA-Base and TerraMind-Base yield 768-dimensional pooled features. These dimensions apply to the annotated presets, not arbitrary constructor modifications.
   * - Tasks and labels
     - MLM's ``similarity-search`` task describes the embeddings used for neighbor search. The supported ``stac_model`` task vocabulary has no feature-extraction entry. A dataset's classification or segmentation task does not turn the encoder's output into class predictions. No ``classification:classes`` field is fabricated for embedding coordinates.
   * - Pretraining
     - TorchGeo's enum metadata identifies SSL4EO-S12 for the selected ResNets and the three pretraining datasets named by DOFA. TerraMind's paper identifies TerraMesh. RCF samples random filters and has ``mlm:pretrained = false`` with an explicit null source. The untagged timm preset's training dataset is left unspecified rather than inferred from the ResNet architecture.
   * - Dataset statistics
     - Core STAC band statistics describe the dataset's train-split raw values. Under dataset normalization, MLM ``value_scaling`` separately records the actual per-channel z-score, including the implementation's minimum standard deviation. Simple min-max scaling is recorded directly. Composed or model-native pipelines use a source expression so conversions and clipping are not mistaken for a single z-score.
   * - Radar and wavelengths
     - EuroSAT-SAR VV/VH stay radar bands in their declared dB unit, with no EO wavelength. DOFA's adapter reuses the wrapper's wavelength resolver and records its conditioning separately. Its 3.75 micrometer SAR placeholder is a model code, not a physical optical wavelength, and is never copied into ``eo:center_wavelength``.
   * - Multimodality
     - The TerraMind wrapper accepts one tensor and constructs one modality dictionary internally. Each preset describes only S2L2A, RGB, or S1GRD, with the selected source indices and model band order resolved by the existing wrapper utilities. The S2L2A branch can omit unavailable channels. The all-band EuroSAT example has 13 incoming channels but selects 12 for that branch, excluding cirrus.
   * - Framework and precision
     - The wrappers are PyTorch modules and datasets emit float32. Definitions describe ordinary float32 inference, not autocast or quantized deployment. Training framework version, total parameters, hardware requirements, and memory use are not inferred from the local environment or architecture name.
   * - Space and time
     - Geometry and bbox are null because supported inference geography is not established by these presets. ``datetime`` records metadata creation, explicitly identified by ``geo-eval:datetime_role``, not a guessed publication date or training period. Evaluation-dataset geography is not advertised as the encoder's training footprint.

Band identifiers combine sensor and canonical name, such as ``s2:red`` and ``s1:vv``, to distinguish overlapping multimodal band names. The STAC 1.1 ``bands`` objects carry data type, unit when declared, raw statistics, and known ``eo:center_wavelength`` values in micrometers. The source Asset references the same band names as required by STAC's shared-band rules. EO 2.0 extends these core Band Objects. A duplicate EO 1.x or Raster 1.x band inventory is unnecessary.

The Scientific extension carries publication references. Processing level, GSD, CRS, nodata, sensor platform, and SAR acquisition details are omitted where the model and ``BandSpec`` definitions do not establish them. Modality names such as S2L2A and S1GRD describe the checkpoint's intended input domain, not proof of an evaluation dataset's processing level. When authoritative acquisition metadata becomes available, use Processing for lineage and level, SAR for radar acquisition properties, and Projection for the data grid rather than inferring them from a model name. Use Classification for a trained head's class codes and DataCube for real named meteorological or temporal variables, not anonymous embedding coordinates.

Evaluation datasets have a separate ``related`` link to their definition and an explicit evaluation role under ``geo-eval:dataset``. They are not labeled as training data. ML-AOI split links, Label annotations, File checksums, VCS revisions, and training extents require source-backed dataset or artifact records and are not invented. Public checkpoint URLs retain the commit already provided by TorchGeo. The initial source-based definitions have no generated checkpoint checksum.

Scope and interoperability
--------------------------

The integration follows the `fAIr-models strategy <https://github.com/hotosm/fAIr-models/tree/develop/models>`__ of colocating metadata with a model and identifying source, weights, and entrypoints separately. The runnable archive example demonstrates the PT2 metadata-embedding approach discussed in ``torchgeo/torchgeo#2880``. The supplied Resoterre ``notebooks/ml-model-package/unet_rdps_to_hrdps/unet_rdps_to_hrdps.json`` is a useful complementary example of separate input tensors, DataCube meteorological variables, scientific references, and artifact provenance. This implementation keeps those distinctions instead of describing every tensor axis as a spectral band or copying Resoterre's application-specific grid, dates, and license.

The declared MLM schema URI comes from ``stac_model.schema.MLModelExtension``, not a separately hard-coded version. Published ``stac-model`` 0.6.1 advertises MLM 1.5.2. The supplied MLM development checkout advertises MLM 1.6.0. STAC 1.1 core bands, EO 2.0, and the fields used here work with both. Schema-valid Pydantic properties alone do not validate STAC core, band cross-references, or Asset role rules, which is why the online demonstration also performs full Item validation.

The ``stac_model.torch.from_torch`` helper is not used to infer these encoder interfaces. Its current inference utilities look for U-Net/EfficientNet-style ``encoder._conv_stem.weight`` and ``segmentation_head.0.weight`` keys and generate class outputs. A convolution's kernel size is not the wrapper's input image size, and these encoders have no such segmentation head. Explicit preset annotations, existing band adapters, and resolved input settings avoid those assumptions. The archive helper embeds MLM properties, while the catalog Item retains the full STAC band definitions, source Assets, and evaluation context.

Only annotated, unmodified packaged presets and single-image inputs are supported initially. Constructor overrides, unreviewed presets, and temporal selections fail explicitly rather than retaining stale output dimensions or making up temporal axes. Existing band-mapping and wavelength utilities reject incompatible fixed-band selections. Catalog generation is not a full runtime compatibility check for every dataset, normalization, or native image size. In particular, a source expression documents model-native preprocessing but does not execute it or prove its backend dependencies are installed. Normalization and precision capabilities still need verification when constructing a model for deployment.
