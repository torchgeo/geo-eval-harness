"""Copy-paste skeleton for external model contributions.

This file is **not** part of the public ``geo_eval_harness.models`` namespace.
Copy it to your working directory, fill in the TODO sections, and follow
``docs/user/eval_own_model.rst`` to run the model or add it to the catalog.
"""

import logging
from typing import override

import torch
import torch.nn as nn

from geo_eval_harness.datasets.base import BandSpec
from geo_eval_harness.models.interface import BenchModel

logger = logging.getLogger(__name__)


class NewModel(BenchModel):
    """Template BenchModel subclass — fill in the TODOs before running.

    The runner passes ``bands`` and ``normalization`` explicitly for each dataset.
    ``BenchModel.__init__`` sets ``self.num_channels`` to ``len(bands)``.

    If your backbone always normalizes raw inputs internally, changing the constructor
    default is not enough. Set ``handles_own_normalization = True`` on the class to
    bypass shared normalization.
    Set ``fixed_normalization`` to report the policy your backbone applies. See
    "Implementing normalization" in ``docs/user/eval_own_model.rst``.

    Args:
        bands: Ordered list of :class:`BandSpec` from the dataset wrapper.
            Do **not** include ``bands`` in the model YAML - the runner
            injects it at construction time.
        pretrained: Load pretrained weights (default: ``True``).
        normalization: Input strategy forwarded to ``BenchModel``.
    """

    def __init__(
        self,
        bands: list[BandSpec],
        *,
        pretrained: bool = True,
        normalization: str = "bandspec_zscore",
        # TODO: add any extra kwargs your backbone needs and mirror them in
        #       src/geo_eval_harness/conf/model/<name>.yaml
        **kwargs: object,
    ) -> None:
        super().__init__(bands=bands, normalization=normalization, **kwargs)
        self.backbone = nn.Identity()  # TODO: replace with your backbone
        logger.info(
            "NewModel initialized with %d input channels (pretrained=%s)",
            self.num_channels,
            pretrained,
        )

    @override
    def _forward_patch_features(self, images: torch.Tensor) -> torch.Tensor:
        """Return embeddings ``(B, K)`` from the backbone.

        ``forward_patch_features`` already called ``normalize_inputs``. Do not
        apply the same normalization again here.

        Args:
            images: Tensor of shape ``(B, C, H, W)``, still raw if the backbone
                handles normalization internally or the user selected ``none``.

        Returns:
            Embedding tensor of shape ``(B, K)``.
        """
        x = self.backbone(images)
        if x.ndim == 4:
            x = x.flatten(start_dim=2).mean(dim=-1)
        return x
