"""Model interface for geo-eval-harness."""

from abc import ABC, abstractmethod
from typing import ClassVar, override

import torch
import torch.nn as nn

from geo_eval_harness.datasets.base import BandSpec

from ._input_units import InputUnit
from ._normalization import NormalizationStrategy, build_normalizer


class BenchModel(nn.Module, ABC):
    """Abstract base interface for benchmarkable models.

    Args:
        bands: Ordered list of :class:`BandSpec` describing the input
            channels.  Length determines :attr:`num_channels`.
        normalization: Input-normalization strategy name (one of
            ``bandspec_zscore`` / ``model_native`` / ``minmax`` /
            ``minmax_zscore`` / ``identity``).  Defaults to
            ``"bandspec_zscore"``.

    Subclasses may declare:

    * ``expected_input_unit`` — what scale the pretrained backbone was
      fed at training (e.g. ``s2_dn``, ``reflectance_0_1``, ``uint8``).
      Used by the ``model_native`` strategy.
    * ``pretrain_mean`` / ``pretrain_std`` — per-channel normalization
      applied *after* unit conversion under ``model_native``.
    """

    expected_input_unit: InputUnit | None = None
    pretrain_mean: list[float] | None = None
    pretrain_std: list[float] | None = None

    #: Wrappers such as OlmoEarth normalize internally.
    #: Skip the unused strategy normalizer and its ``expected_input_unit`` validation.
    handles_own_normalization: bool = False

    #: Whether the wrapper exposes a final BCHW feature map.
    supports_spatial_features: ClassVar[bool] = False

    #: Whether intermediate layers can be aligned to spatial grids for fusion.
    supports_spatial_layer_fusion: ClassVar[bool] = True

    #: ``"nhwc"`` when hooked 4D stage maps are channels-last (Swin), ``"nchw"`` when they are
    #: channels-first at any grid size; ``None`` lets the segmentation probe infer the layout.
    feature_layout: str | None = None

    #: Regular expression matching the names (as in ``segmentation.layers``) of modules that
    #: return a residual update, ``x = module(x) + x``. The segmentation probe adds such a
    #: module's input to its hooked output, so the feature is the residual stream.
    residual_branch_layers: str | None = None

    #: Square input size of a backbone built for one fixed size; the segmentation probe's
    #: channel dry run uses it instead of 224.
    probe_input_size: int | None = None

    #: Unit of a wrapper's patch_size; physical patches do not imply a fixed pixel grid.
    patch_size_unit: str = "pixels"

    #: Normalization a wrapper always applies, whatever ``normalization`` requests. Declared on
    #: the class so resume can match result rows before the model is built.
    fixed_normalization: ClassVar[NormalizationStrategy | None] = None

    def __init__(
        self,
        bands: list[BandSpec],
        normalization: NormalizationStrategy | str = NormalizationStrategy.BANDSPEC_ZSCORE,
        **unexpected: object,
    ) -> None:
        if unexpected:
            raise TypeError(
                f"{type(self).__name__} got unexpected keyword arguments {sorted(unexpected)}."
            )
        super().__init__()
        if not bands:
            raise ValueError("BenchModel requires a non-empty list of BandSpec.")
        self.bands: list[BandSpec] = list(bands)
        self.num_channels: int = len(self.bands)
        self.normalization = NormalizationStrategy(normalization)
        if self.handles_own_normalization:
            self._normalizer = lambda x: x
            return
        self._normalizer = build_normalizer(
            self.normalization,
            bands=self.bands,
            expected_input_unit=self.expected_input_unit,
            pretrain_mean=self.pretrain_mean,
            pretrain_std=self.pretrain_std,
        )

    def normalize_inputs(self, images: torch.Tensor) -> torch.Tensor:
        """Apply the configured normalization strategy."""
        return self._normalizer(images)

    @property
    def effective_normalization(self) -> str:
        """Return the input-normalization policy applied by this model.

        Most wrappers apply ``normalization`` directly. Wrappers with an
        internal pretrained normalization pipeline set :attr:`fixed_normalization`
        so result metadata describes the policy that actually reached the
        backbone, rather than merely the requested dataset setting.
        """
        return (self.fixed_normalization or self.normalization).value

    @abstractmethod
    def _forward_patch_features(self, images: torch.Tensor) -> torch.Tensor:
        """Subclass hook — receives normalized ``(B, C, H, W)``, returns ``(B, K)``.

        Inputs have already passed through :meth:`normalize_inputs`.
        Implementations should only call the backbone.

        Args:
            images: Normalized input tensor of shape ``(B, C, H, W)``.

        Returns:
            Embeddings tensor of shape ``(B, K)``.
        """
        raise NotImplementedError

    def forward_patch_features(self, images: torch.Tensor) -> torch.Tensor:
        """Return a batch of vector embeddings ``(B, K)`` from raw inputs.

        Keep this method unchanged in subclasses.
        Override :meth:`normalize_inputs` to change normalization.
        Override :meth:`_forward_patch_features` to change the backbone forward.
        """
        return self._forward_patch_features(self.normalize_inputs(images))

    def _forward_spatial_features(
        self, images: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[float, float]]:
        """Return spatial features from normalized inputs."""
        raise NotImplementedError(f"{type(self).__name__} does not expose spatial features.")

    def forward_spatial_features(
        self, images: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[float, float]]:
        """Return a BCHW feature map and its valid (height, width) fractions.

        The fractions describe the top-left portion of the map corresponding to
        the unpadded image. A model that does not pad returns ``(1.0, 1.0)``.
        """
        if not self.supports_spatial_features:
            raise NotImplementedError(f"{type(self).__name__} does not expose spatial features.")
        return self._forward_spatial_features(self.normalize_inputs(images))

    @override
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Alias for :meth:`forward_patch_features`."""
        return self.forward_patch_features(images)

    def forward_batch(
        self, images: torch.Tensor, *, doy: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Forward images, ignoring date metadata for date-independent models."""
        del doy
        return self(images)


def forward_model_batch(
    model: nn.Module, images: torch.Tensor, *, doy: torch.Tensor | None = None
) -> torch.Tensor:
    """Preserve optional dates without changing raw torch model interfaces."""
    if isinstance(model, BenchModel):
        return model.forward_batch(images, doy=doy)
    return model(images)
