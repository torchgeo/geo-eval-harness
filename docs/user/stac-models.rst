STAC Machine Learning Model definitions
========================================

Install ``geo-eval-harness[mlm]`` to describe configured encoders using the `STAC MLM extension <https://github.com/stac-extensions/mlm/blob/main/README.md#machine-learning-model-extension-specification>`__. Each preset's ``mlm`` section records architecture, pretraining provenance, and model-specific mapping decisions. The resolver combines these annotations with the selected dataset and effective run settings.

Resolve a model
---------------

.. code-block:: python

   from geo_eval_harness.config.run import RunConfig
   from geo_eval_harness.config.schema import ModelConfig
   from geo_eval_harness.mlm import GeoEvalMLModelProperties, list_mlm_models, model_to_stac

   config = RunConfig(model=ModelConfig(name="rcf"), datasets=["eurosat"])
   item = model_to_stac(config, "eurosat")
   metadata = GeoEvalMLModelProperties.model_validate(item.properties)
   assert metadata.output[0].name == "embeddings"

``list_mlm_models()`` lists packaged presets with reviewed STAC Machine Learning Model (MLM) annotations. Resolution reads configuration and band metadata, keeping model construction and checkpoint downloads separate. ``GeoEvalMLModelProperties`` extends the ``stac-model`` properties class to retain the standard ``mlm:hyperparameters`` field. ``export_model_to_pt2(item, model, path)`` packages any compatible PyTorch model with those same resolved properties and adds its export Asset. Use packaged presets and single-image inputs. Pass ``source_root`` with a raw repository URL containing a commit to pin the source Assets.

Mappings
--------

`Model inputs <https://github.com/stac-extensions/mlm/blob/main/README.md#model-input-object>`__ describe float32 tensors at the wrapper boundary. Selected ``BandSpec`` entries determine channel count and order, and the resolved image size determines the spatial dimensions. `Model outputs <https://github.com/stac-extensions/mlm/blob/main/README.md#model-output-object>`__ describe embedding vectors, with dimensions supplied by the preset or its band-dependent resolver.

Run input choices belong in ``mlm:input``: band names and order, tensor shape, resize method, and the effective scaling or preprocessing. The preset's ``fixed_normalization``, ``preprocessing``, and ``native_preprocessing`` annotations describe wrapper behavior when it differs from the run's normalization setting. Encoder construction parameters that affect the described model belong in ``mlm:hyperparameters``. Architecture, pretraining status/source, and checkpoint/source Assets use their dedicated MLM fields. The generic ``geo-eval:configuration`` copy is intentionally omitted because it repeated these standard properties and could disagree with them.

Use `band definitions <https://github.com/stac-extensions/mlm/blob/main/README.md#bands-and-statistics>`__ to match input channels to STAC 1.1 Band Objects. They carry sensor-qualified names, raw dataset statistics, declared units, and EO center wavelengths. Follow the `related-extension recommendations <https://github.com/stac-extensions/mlm/blob/main/best-practices.md#stac-bands-eo-raster-and-datacube-extensions>`__ when adding spectral, raster, or named-variable metadata.

`Value scaling <https://github.com/stac-extensions/mlm/blob/main/README.md#value-scaling-object>`__ and `preprocessing expressions <https://github.com/stac-extensions/mlm/blob/main/README.md#model-input-object>`__ describe processing embedded in the wrapper. Call ``forward_patch_features`` with raw dataset values after the run's spatial resize. The wrapper applies the recorded normalization and channel mapping.

The model and embedding output use MLM's ``similarity-search`` task because the vectors support nearest-neighbor retrieval. The selected benchmark's classification or segmentation task and its class labels describe the evaluation data, not this encoder's embedding output. They are therefore not copied into ``mlm:tasks``, ``classification:classes``, or custom ``geo-eval:*`` fields. Use the `Label <https://github.com/stac-extensions/label>`__ extension for classes attached to actual labeled STAC data, and the `ML-AOI <https://github.com/stac-extensions/ml-aoi>`__ extension to link real training, validation, and test split Collections. The current benchmark definitions do not provide those STAC data records or label assets, so the Item instead has a standard ``related`` link to the evaluation dataset definition. ``num_classes`` is derivable from the labels and is not duplicated on the model.

`Model Assets <https://github.com/stac-extensions/mlm/blob/main/README.md#model-asset>`__ identify source, configuration, and available checkpoints. Pretraining provenance comes from model annotations, while the evaluation dataset has a separate ``related`` link. Adapter-specific conditioning that has no MLM input field is retained in ``geo-eval:conditioning`` only when present. Use the `Scientific extension <https://github.com/stac-extensions/mlm/blob/main/best-practices.md#scientific-extension>`__ for publication references and the `space/time guidance <https://github.com/stac-extensions/mlm/blob/main/best-practices.md#using-stac-common-metadata-fields-for-the-mlm-extension>`__ for documented applicability extents. Generated Items record their metadata creation time with the standard ``created`` property.

A run seed appears in ``mlm:hyperparameters`` only when it changes the model itself, as it does for RCF's randomly initialized filter bank. A seed used only for evaluation sampling or probe initialization is not a property of the encoder and is not copied into its model Item.

Demonstrations
--------------

.. code-block:: bash

   python docs/examples/stac_models.py /tmp/geo-eval-mlm
   python docs/examples/stac_models.py /tmp/geo-eval-mlm --package-model rcf --validate-online

The example writes a STAC Catalog for representative encoders. ``--validate-online`` validates the Items against STAC and their declared extension schemas. ``--package-model`` demonstrates `PyTorch model packaging <https://github.com/stac-extensions/mlm/blob/main/README_STAC_MODEL.md#exporting-and-packaging-pytorch-models-transforms-and-model-metadata>`__ for a selected example model: it embeds the resolved MLM properties in a PT2 archive, reloads the model and metadata, and compares inference outputs.
