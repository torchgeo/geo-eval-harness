STAC model definitions
======================

Install ``geo-eval-harness[mlm]`` to describe configured encoders using the `STAC MLM extension <https://github.com/stac-extensions/mlm/blob/main/README.md#machine-learning-model-extension-specification>`__. Each preset's ``mlm`` section records architecture, pretraining provenance, and model-specific mapping decisions. The resolver combines these annotations with the selected dataset and effective run settings.

Resolve a model
---------------

.. code-block:: python

   from stac_model.schema import MLModelProperties

   from geo_eval_harness.config.run import RunConfig
   from geo_eval_harness.config.schema import ModelConfig
   from geo_eval_harness.mlm import model_to_stac

   config = RunConfig(model=ModelConfig(name="rcf"), datasets=["eurosat"])
   item = model_to_stac(config, "eurosat")
   metadata = MLModelProperties.model_validate(item.properties)
   assert metadata.output[0].name == "embeddings"

``list_mlm_models()`` lists annotated presets. Resolution reads configuration and band metadata, keeping model construction and checkpoint downloads separate. Use packaged presets and single-image inputs. Pass ``source_root`` with a raw repository URL containing a commit to pin the source Assets.

Mappings
--------

`Model inputs <https://github.com/stac-extensions/mlm/blob/main/README.md#model-input-object>`__ describe float32 tensors at the wrapper boundary. Selected ``BandSpec`` entries determine channel count and order, and the resolved image size determines the spatial dimensions. `Model outputs <https://github.com/stac-extensions/mlm/blob/main/README.md#model-output-object>`__ describe embedding vectors, with dimensions supplied by the preset or its band-dependent resolver.

Encoder construction parameters, including seeds that initialize model parameters, belong in `model hyperparameters <https://github.com/stac-extensions/mlm/blob/main/README.md#model-hyperparameters-object>`__.

Use `band definitions <https://github.com/stac-extensions/mlm/blob/main/README.md#bands-and-statistics>`__ to match input channels to STAC 1.1 Band Objects. They carry sensor-qualified names, raw dataset statistics, declared units, and EO center wavelengths. Follow the `related-extension recommendations <https://github.com/stac-extensions/mlm/blob/main/best-practices.md#stac-bands-eo-raster-and-datacube-extensions>`__ when adding spectral, raster, or named-variable metadata.

`Value scaling <https://github.com/stac-extensions/mlm/blob/main/README.md#value-scaling-object>`__ and `preprocessing expressions <https://github.com/stac-extensions/mlm/blob/main/README.md#processing-expression>`__ describe processing embedded in the wrapper. Call ``forward_patch_features`` with raw dataset values after the run's spatial resize. The wrapper applies the recorded normalization and channel mapping.

Embeddings are identified by their output name and the ``embedding`` keyword. ``embedding`` is not yet in MLM's `task vocabulary <https://github.com/stac-extensions/mlm/blob/main/README.md#task-enum>`__. Until standardized, these Items use the schema-permitted empty task list.

`Model Assets <https://github.com/stac-extensions/mlm/blob/main/README.md#model-asset>`__ identify source, configuration, and available checkpoints. Pretraining provenance comes from model annotations, while the evaluation dataset has a separate ``related`` link. Use the `Scientific extension <https://github.com/stac-extensions/mlm/blob/main/best-practices.md#scientific-extension>`__ for publication references and the `space/time guidance <https://github.com/stac-extensions/mlm/blob/main/best-practices.md#using-stac-common-metadata-fields-for-the-mlm-extension>`__ for documented applicability extents. Because foundation models are not tied to one scene, ``model_to_stac`` sets ``geometry=None``, ``bbox=None``, and ``datetime=created``. Metadata creation time uses the standard ``created`` property.

Demonstrations
--------------

.. code-block:: console

   $ uv run python docs/examples/stac_models.py /tmp/geo-eval-mlm
   $ uv run python docs/examples/stac_models.py /tmp/geo-eval-mlm --package-rcf --validate-online

The example writes a STAC Catalog for representative encoders. ``--validate-online`` validates the Items against STAC and their declared extension schemas. ``--package-rcf`` (requires ``torch>=2.8``) demonstrates `PyTorch model packaging <https://github.com/stac-extensions/mlm/blob/main/README_STAC_MODEL.md#exporting-and-packaging-pytorch-models-transforms-and-model-metadata>`__: it embeds MLM properties in a PT2 archive, reloads the model and metadata, and compares inference outputs.
