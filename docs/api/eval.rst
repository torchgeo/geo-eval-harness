Evaluation
==========

The evaluation pipeline lives in :mod:`geo_eval_harness.main` and a few
focused sub-modules.  Each evaluation method (KNN-5, linear probe,
segmentation, intrinsic dimension) consumes per-split feature embeddings
or raw images and produces :class:`~geo_eval_harness.results.EvaluationResult` rows.
Image orchestration accepts
:class:`~geo_eval_harness.config.run.RunConfig`; see :doc:`cli` for loading,
preset resolution, and the separate standalone measurement schemas.

Result schema
-------------

.. currentmodule:: geo_eval_harness.results

.. autoclass:: EvaluationResult

Feature extraction
------------------

.. currentmodule:: geo_eval_harness.main

.. autofunction:: embed_split

Bootstrap helpers
-----------------

.. autofunction:: geo_eval_harness.results.bootstrap_accuracy
.. autofunction:: geo_eval_harness.results.bootstrap_map
.. autofunction:: geo_eval_harness.results.classification_scores
.. autoclass:: geo_eval_harness.results.ClassificationScores
   :members:

KNN-5 evaluation
----------------

.. autofunction:: evaluate_knn

.. currentmodule:: geo_eval_harness.knn
.. autoclass:: KNNClassifier

Linear probing
--------------

.. currentmodule:: geo_eval_harness.main
.. autofunction:: evaluate_logistic

.. currentmodule:: geo_eval_harness.linear
.. autoclass:: LogisticRegression

Few-shot linear probing
-----------------------

.. currentmodule:: geo_eval_harness.main
.. autofunction:: evaluate_few_shot
.. autofunction:: evaluate_few_shot_episode
.. autofunction:: select_few_shot_c

.. currentmodule:: geo_eval_harness.few_shot
.. autofunction:: few_shot_indices

Segmentation
------------

.. currentmodule:: geo_eval_harness.main
.. autofunction:: evaluate_segmentation
.. autoclass:: LoaderSplits
.. autoclass:: SegmentationOutcome

.. currentmodule:: geo_eval_harness.segmentation_probe
.. autoclass:: SegmentationProbe
.. autoexception:: NonFiniteFeaturesError

.. currentmodule:: geo_eval_harness.segmentation_task
.. autoclass:: SegmentationSolver
.. autoclass:: SweepSegmentationSolver
.. autoclass:: EpochRecord

.. currentmodule:: None

.. data:: geo_eval_harness.segmentation_task.SegMetrics

   Type alias for ``dict[str, float]`` mapping segmentation metric names to their values.

.. currentmodule:: geo_eval_harness.epoch_metrics
.. autoclass:: EpochMetricsWriter

Intrinsic dimension
-------------------

See :doc:`intrinsic_dim` for the standalone module API; the orchestration
function lives in :mod:`geo_eval_harness.main`:

.. currentmodule:: geo_eval_harness.main
.. autofunction:: evaluate_intrinsic_dim

Result I/O
----------

.. currentmodule:: geo_eval_harness.results

.. autofunction:: append_rows_atomic
