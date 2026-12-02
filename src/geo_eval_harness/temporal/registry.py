"""Name registries for compositors, temporal aggregators, and embedding decoders.

Each registry maps a config name to a factory. Implementations register themselves with
``@REGISTRY.register("name")`` in the module the registry names, which is imported on first use,
so validating a config never constructs a model.
"""

import importlib
from collections.abc import Callable, Iterator
from typing import Protocol, override, runtime_checkable

import torch
from torch import nn

from geo_eval_harness.temporal.series import TemporalSeries


@runtime_checkable
class Compositor(Protocol):
    """Turn a raw acquisition series into the series an input configuration specifies."""

    def __call__(self, series: TemporalSeries) -> TemporalSeries:
        """Return the composited series; frames without a valid observation are flagged invalid."""
        ...


class TemporalAggregator(nn.Module):
    """Reduce per-frame embeddings to one embedding map.

    Factories are called as ``factory(channels=C, steps=T, positional_encoding=pe)`` and the
    module must set :attr:`out_channels`.
    """

    out_channels: int

    @override
    def forward(
        self, features: torch.Tensor, *, doy: torch.Tensor, frame_valid: torch.Tensor
    ) -> torch.Tensor:
        """Map ``(B, T, C, h, w)`` features with ``(B, T)`` dates and validity to ``(B, C', h, w)``.

        Invalid frames must not influence the output; a sample with no valid frame yields zeros.
        """
        raise NotImplementedError


class EmbeddingDecoder(nn.Module):
    """Decode one ``(B, C, h, w)`` embedding map into ``(B, K, H, W)`` predictions.

    Factories are called as ``factory(in_channels=C, num_outputs=K, widths=widths)``.
    """

    @override
    def forward(self, embedding: torch.Tensor, output_size: tuple[int, int]) -> torch.Tensor:
        """Return dense predictions at ``output_size``."""
        raise NotImplementedError


class Registry[T]:
    """A name-to-factory mapping populated by importing ``module``."""

    def __init__(self, kind: str, module: str) -> None:
        self.kind = kind
        self._module = module
        self._factories: dict[str, Callable[..., T]] = {}

    def register(self, name: str) -> Callable[[Callable[..., T]], Callable[..., T]]:
        """Return a decorator that registers a factory under ``name``."""

        def decorator(factory: Callable[..., T]) -> Callable[..., T]:
            if name in self._factories:
                raise ValueError(f"{self.kind} {name!r} is already registered")
            self._factories[name] = factory
            return factory

        return decorator

    def names(self) -> tuple[str, ...]:
        """Return the registered names in sorted order."""
        importlib.import_module(self._module)
        return tuple(sorted(self._factories))

    def build(self, name: str, **kwargs: object) -> T:
        """Construct the implementation registered under ``name``."""
        if name not in self.names():
            raise ValueError(f"Unknown {self.kind} {name!r}; choose from {list(self.names())}")
        return self._factories[name](**kwargs)

    def __contains__(self, name: object) -> bool:
        return name in self.names()

    def __iter__(self) -> Iterator[str]:
        return iter(self.names())


COMPOSITORS: Registry[Compositor] = Registry(
    "input configuration", "geo_eval_harness.temporal.compositing"
)
AGGREGATORS: Registry[TemporalAggregator] = Registry(
    "temporal aggregator", "geo_eval_harness.temporal.aggregators"
)
DECODERS: Registry[EmbeddingDecoder] = Registry(
    "embedding decoder", "geo_eval_harness.temporal.decoders"
)
