"""Time-series evaluation: input configurations, temporal aggregation, and embedding decoders.

A temporal run encodes each sample once with a frozen backbone, stores the per-frame (or native)
embeddings, then trains an aggregator and a decoder on the stored embeddings.
"""

from geo_eval_harness.temporal.encoding import SeriesEncoder
from geo_eval_harness.temporal.registry import (
    AGGREGATORS,
    COMPOSITORS,
    DECODERS,
    Compositor,
    EmbeddingDecoder,
    Registry,
    TemporalAggregator,
)
from geo_eval_harness.temporal.series import TemporalBatch, TemporalSeries, collate_series

__all__ = [
    "AGGREGATORS",
    "COMPOSITORS",
    "DECODERS",
    "Compositor",
    "EmbeddingDecoder",
    "Registry",
    "SeriesEncoder",
    "TemporalAggregator",
    "TemporalBatch",
    "TemporalSeries",
    "collate_series",
]
