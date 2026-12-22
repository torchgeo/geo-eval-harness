STAC MLM definitions
====================

.. module:: geo_eval_harness.mlm

Resolve annotated model presets and dataset metadata into STAC MLM Items
without constructing models, reading samples, or downloading checkpoints.
Install the ``mlm`` extra before importing this module; see
:doc:`/user/stac-models` for examples.

Public API
----------

.. autofunction:: list_mlm_models

.. autofunction:: model_to_stac

Preset schema
-------------

.. autoclass:: geo_eval_harness.config.presets.ModelMLM
   :members:
