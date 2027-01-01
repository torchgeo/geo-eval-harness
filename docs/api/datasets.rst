geo_eval_harness.datasets
=========================

.. module:: geo_eval_harness.datasets

Every benchmark dataset is a subclass of :class:`BenchDataset` that declares
its metadata (bands, number of classes, task type, split sizes) and knows how
to produce a PyTorch :class:`~torch.utils.data.Dataset` for each split.
Look up a wrapper by its CLI name with :func:`get_bench_dataset_class`, for example ``get_bench_dataset_class("eurosat-spatial")`` or ``get_bench_dataset_class("flair2")``.

Base classes
------------

.. autoclass:: BenchDataset
.. autoclass:: BandSpec

``BenchDataset.resolve_band_specs()`` translates ``rgb``, ``all``, or an ordered iterable of band names into the dataset's existing ``BandSpec`` objects without loading samples. RGB selection follows each dataset's metadata, including grayscale and SAR datasets.

Loading API
-----------

.. autofunction:: get_datasets
.. autofunction:: get_dataset_task
.. autofunction:: get_bench_dataset_class
.. autofunction:: list_datasets

GeoBench V1 (classification)
----------------------------

V1 datasets use the ``m-`` prefix on the command line. They read JSON-metadata WebDataset shards or HDF5 files with JSON metadata and expose ``train``/``val``/``test`` splits plus dataset-specific partitions.

.. autoclass:: MBigEarthNet
.. autoclass:: MBrickKiln
.. autoclass:: MEurosat
.. autoclass:: MForestnet
.. autoclass:: MPv4ger
.. autoclass:: MSo2Sat

GeoBench V2 — classification
----------------------------

.. autoclass:: BENV2
.. autoclass:: Forestnet
.. autoclass:: So2Sat
.. autoclass:: TreeSatAI

GeoBench V2 — segmentation
--------------------------

.. autoclass:: BurnScars
.. autoclass:: CaFFe
.. autoclass:: CloudSEN12
.. autoclass:: DynamicEarthNet
.. autoclass:: FLAIR2
.. autoclass:: FieldsOfTheWorld
.. autoclass:: KuroSiwo
.. autoclass:: PASTIS
.. autoclass:: SpaceNet2
.. autoclass:: SpaceNet7

Other segmentation
------------------

.. autoclass:: OpenCities

torchgeo wrappers
-----------------

.. autoclass:: EuroSAT

.. autoclass:: EuroSATSpatial

.. autoclass:: RESISC45

.. autoclass:: AID

.. autoclass:: HOTOSMBuildings

.. autoclass:: OpenEarthMapSAR

.. autoclass:: LoveDA

.. autoclass:: Sen1Floods11Base

.. autoclass:: Sen1Floods11S1

.. autoclass:: Sen1Floods11S2

.. autoclass:: BRIGHTPostSAR

.. autoclass:: BRIGHTPostSARRGB

.. autoclass:: OSCDPost

.. autoclass:: PLANTEUR
.. autoclass:: PLANTEURLOIOGuadeloupe
   :no-show-inheritance:
.. autoclass:: PLANTEURLOIOGuyane
   :no-show-inheritance:
.. autoclass:: PLANTEURLOIOMartinique
   :no-show-inheritance:
.. autoclass:: PLANTEURLOIOMayotte
   :no-show-inheritance:
.. autoclass:: PLANTEURLOIOReunion
   :no-show-inheritance:

.. autoclass:: KelpSameCoast
.. autoclass:: KelpNewCoasts
   :no-show-inheritance:
.. autoclass:: KelpNewCoastsNAIP
   :no-show-inheritance:

.. autoclass:: UCMerced

Other datasets
--------------

.. autoclass:: EuroSATSAR
.. autoclass:: EuroSATSARSpatial
.. autoclass:: InfraBenchCLS
.. autoclass:: EuroSATL
   :no-show-inheritance:
.. autoclass:: EuroSATLSpatial
.. autoclass:: BigEarthNetL
   :no-show-inheritance:
.. autoclass:: LC100L
   :no-show-inheritance:
