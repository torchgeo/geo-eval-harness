"""Temporal aggregators registered in :data:`~geo_eval_harness.temporal.registry.AGGREGATORS`.

Every aggregator zeroes invalid frames before reading them, so their content never reaches the
output, and returns zeros for a sample without a valid frame. Features are processed in float32.

Learned aggregators work per pixel: ``h`` and ``w`` are folded into the batch and the resulting
``(T, C)`` sequences are processed in chunks of about :data:`_TOKEN_CHUNK_BUDGET` frames
(frame pairs for self-attention) to bound memory. Their last layer is zero-initialized or their
attention starts uniform, so each starts as the masked temporal mean.
"""

from collections.abc import Iterator
from typing import ClassVar, override

import torch
import torch.nn.functional as F
from torch import nn

from geo_eval_harness.temporal.positional import PositionalEncoding, TemporalPositionalEncoding
from geo_eval_harness.temporal.registry import AGGREGATORS, TemporalAggregator

_NUM_HEADS = 4
_TOKEN_CHUNK_BUDGET = 32768
_MIN_KEY_DIM = 4
_MAX_KEY_DIM = 32


def _effective_heads(channels: int) -> int:
    """Return the largest divisor of ``channels`` not above :data:`_NUM_HEADS`."""
    return next(h for h in range(min(_NUM_HEADS, channels), 0, -1) if channels % h == 0)


def _masked_mean(values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Average ``(N, T, ...)`` values over the frames where ``(N, T)`` ``valid`` is set."""
    weights = valid.reshape(*valid.shape, *([1] * (values.ndim - 2))).to(values.dtype)
    return (values * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1)


def _masked_max(features: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Return the channel-wise maximum of ``(B, T, C, h, w)`` features over valid frames."""
    return features.masked_fill(~valid[:, :, None, None, None], -torch.inf).amax(dim=1)


def _attended(valid: torch.Tensor) -> torch.Tensor:
    """Return the frames to attend to: the valid ones, or all frames when none is valid."""
    return valid | ~valid.any(dim=1, keepdim=True)


def _masked_softmax(logits: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Softmax ``(N, T, heads)`` logits over valid frames, finite for all-invalid rows."""
    return logits.masked_fill(~_attended(valid).unsqueeze(-1), -torch.inf).softmax(dim=1)


def _zero_init(layer: nn.Linear) -> nn.Linear:
    """Zero a linear layer's weight and bias so its residual branch starts at zero."""
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


def _residual_mlp(channels: int) -> nn.Sequential:
    """Return ``LayerNorm -> Linear(C, C) -> GELU -> Linear(C, C)`` with a zero last layer."""
    return nn.Sequential(
        nn.LayerNorm(channels),
        nn.Linear(channels, channels),
        nn.GELU(),
        _zero_init(nn.Linear(channels, channels)),
    )


class _MaskedAggregator(TemporalAggregator):
    """Validate inputs, zero invalid frames, and zero the output of samples with no valid frame.

    Subclasses implement :meth:`_aggregate` on float32 features whose invalid frames are zero.
    Aggregators that ignore frame order and dates set ``uses_frame_order = False`` and reject any
    positional encoding but ``none``.
    """

    channel_multiplier: ClassVar[int] = 1
    uses_frame_order: ClassVar[bool] = True

    def __init__(
        self, *, channels: int, steps: int, positional_encoding: PositionalEncoding
    ) -> None:
        super().__init__()
        if channels < 1 or steps < 1:
            raise ValueError(f"channels and steps must be positive, got {channels} and {steps}")
        if not self.uses_frame_order and positional_encoding != "none":
            raise ValueError(
                f"{type(self).__name__} ignores frame order and dates, so positional_encoding "
                f"must be 'none', got {positional_encoding!r}"
            )
        self.channels = channels
        self.steps = steps
        self.out_channels = self.channel_multiplier * channels
        self.positional = TemporalPositionalEncoding(channels, positional_encoding)

    @override
    def forward(
        self, features: torch.Tensor, *, doy: torch.Tensor, frame_valid: torch.Tensor
    ) -> torch.Tensor:
        """Aggregate per-frame features over time.

        Args:
            features: ``(B, T, C, h, w)`` per-frame embeddings; invalid frames are ignored.
            doy: ``(B, T)`` day of year per frame, 0 for padding.
            frame_valid: ``(B, T)`` bool validity per frame.

        Returns:
            Float32 ``(B, out_channels, h, w)`` embeddings, zero for samples with no valid frame.
        """
        if features.ndim != 5 or features.shape[2] != self.channels:
            raise ValueError(
                f"features must be (B, T, {self.channels}, h, w), got {tuple(features.shape)}"
            )
        if frame_valid.shape != features.shape[:2] or doy.shape != features.shape[:2]:
            raise ValueError(
                f"doy and frame_valid must be {tuple(features.shape[:2])}, got "
                f"{tuple(doy.shape)} and {tuple(frame_valid.shape)}"
            )
        valid = frame_valid.to(device=features.device, dtype=torch.bool)
        features = features.float().masked_fill(~valid[:, :, None, None, None], 0.0)
        pooled = self._aggregate(features, doy.to(features.device), valid)
        return torch.where(valid.any(dim=1)[:, None, None, None], pooled, 0.0)

    def _aggregate(
        self, features: torch.Tensor, doy: torch.Tensor, valid: torch.Tensor
    ) -> torch.Tensor:
        """Map masked ``(B, T, C, h, w)`` features to ``(B, out_channels, h, w)``."""
        raise NotImplementedError


@AGGREGATORS.register("mean")
class MeanAggregator(_MaskedAggregator):
    """Mean over valid frames."""

    uses_frame_order = False

    @override
    def _aggregate(
        self, features: torch.Tensor, doy: torch.Tensor, valid: torch.Tensor
    ) -> torch.Tensor:
        return _masked_mean(features, valid)


@AGGREGATORS.register("max")
class MaxAggregator(_MaskedAggregator):
    """Channel-wise maximum over valid frames."""

    uses_frame_order = False

    @override
    def _aggregate(
        self, features: torch.Tensor, doy: torch.Tensor, valid: torch.Tensor
    ) -> torch.Tensor:
        return _masked_max(features, valid)


@AGGREGATORS.register("mean_max")
class MeanMaxAggregator(_MaskedAggregator):
    """Concatenated ``[mean, max]`` over valid frames (``2C`` channels)."""

    channel_multiplier = 2
    uses_frame_order = False

    @override
    def _aggregate(
        self, features: torch.Tensor, doy: torch.Tensor, valid: torch.Tensor
    ) -> torch.Tensor:
        return torch.cat([_masked_mean(features, valid), _masked_max(features, valid)], dim=1)


@AGGREGATORS.register("mean_std")
class MeanStdAggregator(_MaskedAggregator):
    """Concatenated ``[mean, population std]`` over valid frames (``2C`` channels).

    The std is zero for samples with fewer than two valid frames.
    """

    channel_multiplier = 2
    uses_frame_order = False

    @override
    def _aggregate(
        self, features: torch.Tensor, doy: torch.Tensor, valid: torch.Tensor
    ) -> torch.Tensor:
        mean = _masked_mean(features, valid)
        variance = _masked_mean((features - mean.unsqueeze(1)).square(), valid)
        # The floor keeps the sqrt gradient finite for constant series.
        std = variance.clamp(min=1e-12).sqrt()
        several = (valid.sum(dim=1) > 1)[:, None, None, None]
        return torch.cat([mean, torch.where(several, std, 0.0)], dim=1)


@AGGREGATORS.register("mean_mlp")
class MeanMLPAggregator(_MaskedAggregator):
    """Capacity control: mean over valid frames plus a residual per-pixel MLP.

    The MLP (``LayerNorm -> Linear(C, C) -> GELU -> Linear(C, C)``) sees neither frame order nor
    dates. Its hidden width is ``C``, giving ``2C**2 + 4C`` parameters: the size of the residual
    MLP in ``ltae`` and about twice ``attn_pool``, so a learned aggregator that beats it gains from
    temporal modeling rather than from extra capacity.
    """

    uses_frame_order = False

    def __init__(
        self, *, channels: int, steps: int, positional_encoding: PositionalEncoding
    ) -> None:
        super().__init__(channels=channels, steps=steps, positional_encoding=positional_encoding)
        self.mlp = _residual_mlp(channels)

    @override
    def _aggregate(
        self, features: torch.Tensor, doy: torch.Tensor, valid: torch.Tensor
    ) -> torch.Tensor:
        mean = _masked_mean(features, valid)
        return mean + self.mlp(mean.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class _TokenAggregator(_MaskedAggregator):
    """Fold pixels into the batch and pool each pixel's ``(T, C)`` sequence in chunks."""

    def _chunk_cost(self, steps: int) -> int:
        """Return the per-pixel cost counted against :data:`_TOKEN_CHUNK_BUDGET`."""
        return steps

    @override
    def _aggregate(
        self, features: torch.Tensor, doy: torch.Tensor, valid: torch.Tensor
    ) -> torch.Tensor:
        batch, steps, channels, height, width = features.shape
        encoding = self.positional(doy, valid)
        tokens = features.permute(0, 3, 4, 1, 2).reshape(-1, steps, channels)
        sample = torch.arange(batch, device=features.device).repeat_interleave(height * width)
        chunk = max(1, _TOKEN_CHUNK_BUDGET // self._chunk_cost(steps))
        pooled = torch.cat(
            [
                self._pool(tokens[start : start + chunk], encoding[index], valid[index])
                for start, index in _chunks(sample, chunk)
            ]
        )
        return pooled.view(batch, height, width, -1).permute(0, 3, 1, 2)

    def _pool(
        self, tokens: torch.Tensor, encoding: torch.Tensor, valid: torch.Tensor
    ) -> torch.Tensor:
        """Map ``(N, T, C)`` tokens and encodings with ``(N, T)`` validity to ``(N, C')``."""
        raise NotImplementedError


def _chunks(sample: torch.Tensor, chunk: int) -> Iterator[tuple[int, torch.Tensor]]:
    """Yield each chunk's start and the sample index of every token in it."""
    for start in range(0, sample.numel(), chunk):
        yield start, sample[start : start + chunk]


class _SlotConcatAggregator(_TokenAggregator):
    """Mean plus a projection of the ``steps`` frame slots concatenated per pixel.

    Shorter series fill the leading slots and leave the rest invalid; longer ones are rejected.
    Invalid slots are zero.
    """

    def __init__(
        self, *, channels: int, steps: int, positional_encoding: PositionalEncoding
    ) -> None:
        super().__init__(channels=channels, steps=steps, positional_encoding=positional_encoding)
        self.project = self._projection(steps * channels, channels)

    def _projection(self, in_features: int, channels: int) -> nn.Sequential:
        """Return the projection from concatenated slots to ``channels``."""
        raise NotImplementedError

    @override
    def _aggregate(
        self, features: torch.Tensor, doy: torch.Tensor, valid: torch.Tensor
    ) -> torch.Tensor:
        if features.shape[1] > self.steps:
            raise ValueError(
                f"{type(self).__name__} has {self.steps} slots but got {features.shape[1]} frames"
            )
        return super()._aggregate(features, doy, valid)

    @override
    def _pool(
        self, tokens: torch.Tensor, encoding: torch.Tensor, valid: torch.Tensor
    ) -> torch.Tensor:
        slots = (tokens + encoding) * valid.unsqueeze(-1)
        slots = F.pad(slots, (0, 0, 0, self.steps - slots.shape[1]))
        return _masked_mean(tokens, valid) + self.project(slots.flatten(1))


@AGGREGATORS.register("concat_linear")
class ConcatLinearAggregator(_SlotConcatAggregator):
    """Mean plus ``LayerNorm -> Linear(steps * C, C)`` of the concatenated slots.

    Holds ``steps * C**2 + (2 * steps + 1) * C`` parameters.
    """

    @override
    def _projection(self, in_features: int, channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.LayerNorm(in_features), _zero_init(nn.Linear(in_features, channels))
        )


@AGGREGATORS.register("concat_mlp")
class ConcatMLPAggregator(_SlotConcatAggregator):
    """Mean plus ``LayerNorm -> Linear(steps * C, C) -> GELU -> Linear(C, C)`` of the slots.

    Holds ``(steps + 1) * C**2 + (2 * steps + 2) * C`` parameters.
    """

    @override
    def _projection(self, in_features: int, channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Linear(in_features, channels),
            nn.GELU(),
            _zero_init(nn.Linear(channels, channels)),
        )


@AGGREGATORS.register("attn_pool")
class AttentionPoolAggregator(_TokenAggregator):
    """Per-pixel gated attention pooling with one weight per frame and channel group.

    Scores ``Linear(tanh(Linear(LayerNorm(x + pe))))`` weight the raw features of each of the
    ``heads`` channel groups (``heads <= 4``, dividing ``C``). Holds ``C**2 + (3 + heads) * C``
    parameters.
    """

    def __init__(
        self, *, channels: int, steps: int, positional_encoding: PositionalEncoding
    ) -> None:
        super().__init__(channels=channels, steps=steps, positional_encoding=positional_encoding)
        self.heads = _effective_heads(channels)
        gate = nn.Linear(channels, self.heads, bias=False)
        nn.init.zeros_(gate.weight)
        self.score = nn.Sequential(
            nn.LayerNorm(channels), nn.Linear(channels, channels), nn.Tanh(), gate
        )

    @override
    def _pool(
        self, tokens: torch.Tensor, encoding: torch.Tensor, valid: torch.Tensor
    ) -> torch.Tensor:
        weights = _masked_softmax(self.score(tokens + encoding), valid)
        groups = tokens.unflatten(-1, (self.heads, -1))
        return (weights.unsqueeze(-1) * groups).sum(dim=1).flatten(1)


@AGGREGATORS.register("ltae")
class LTAEAggregator(_TokenAggregator):
    """Lightweight temporal attention encoder: a learned master query per channel group.

    Each of the ``heads`` groups (``heads <= 4``, dividing ``C``) attends over the raw features
    with keys ``Linear(LayerNorm(x + pe))`` of width ``d_k = clamp(C // heads, 4, 32)``; a residual
    ``LayerNorm -> Linear(C, C) -> GELU -> Linear(C, C)`` refines the pooled result. Holds
    ``2C**2 + (heads * d_k + 6) * C + 2 * heads * d_k`` parameters.
    """

    def __init__(
        self, *, channels: int, steps: int, positional_encoding: PositionalEncoding
    ) -> None:
        super().__init__(channels=channels, steps=steps, positional_encoding=positional_encoding)
        self.heads = _effective_heads(channels)
        self.key_dim = min(max(channels // self.heads, _MIN_KEY_DIM), _MAX_KEY_DIM)
        self.keys = nn.Sequential(
            nn.LayerNorm(channels), nn.Linear(channels, self.heads * self.key_dim)
        )
        self.query = nn.Parameter(torch.zeros(self.heads, self.key_dim))
        self.mlp = _residual_mlp(channels)

    @override
    def _pool(
        self, tokens: torch.Tensor, encoding: torch.Tensor, valid: torch.Tensor
    ) -> torch.Tensor:
        keys = self.keys(tokens + encoding).unflatten(-1, (self.heads, self.key_dim))
        logits = torch.einsum("hd,nthd->nth", self.query, keys) * self.key_dim**-0.5
        weights = _masked_softmax(logits, valid)
        groups = tokens.unflatten(-1, (self.heads, -1))
        pooled = (weights.unsqueeze(-1) * groups).sum(dim=1).flatten(1)
        return pooled + self.mlp(pooled)


@AGGREGATORS.register("temporal_transformer")
class TemporalTransformerAggregator(_TokenAggregator):
    """Mean plus an attention readout of two pre-LayerNorm Transformer layers over valid frames.

    Each layer has ``heads <= 4`` (dividing ``C``) and a ``2C``-wide GELU feed-forward block.
    Holds ``17C**2 + 26C + 1`` parameters.
    """

    def __init__(
        self, *, channels: int, steps: int, positional_encoding: PositionalEncoding
    ) -> None:
        super().__init__(channels=channels, steps=steps, positional_encoding=positional_encoding)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                channels,
                _effective_heads(channels),
                dim_feedforward=2 * channels,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(2)
        )
        self.readout_norm = nn.LayerNorm(channels)
        self.readout_score = nn.Linear(channels, 1)
        self.out_proj = _zero_init(nn.Linear(channels, channels))

    @override
    def _chunk_cost(self, steps: int) -> int:
        return steps * steps

    @override
    def _pool(
        self, tokens: torch.Tensor, encoding: torch.Tensor, valid: torch.Tensor
    ) -> torch.Tensor:
        ignored = ~_attended(valid)
        state = tokens + encoding
        for layer in self.layers:
            state = layer(state, src_key_padding_mask=ignored)
        state = self.readout_norm(state)
        weights = _masked_softmax(self.readout_score(state), valid)
        return _masked_mean(tokens, valid) + self.out_proj((weights * state).sum(dim=1))


class _DilatedConvBlock(nn.Module):
    """Residual pre-LayerNorm depthwise-separable temporal convolution with kernel 3."""

    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.depthwise = nn.Conv1d(
            channels, channels, kernel_size=3, padding=dilation, dilation=dilation, groups=channels
        )
        self.pointwise = nn.Conv1d(channels, channels, kernel_size=1)

    @override
    def forward(self, tokens: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Update ``(N, T, C)`` tokens, keeping invalid frames at zero."""
        mask = valid.unsqueeze(-1).to(tokens.dtype)
        hidden = (self.norm(tokens) * mask).transpose(1, 2)
        update = self.pointwise(F.gelu(self.depthwise(hidden))).transpose(1, 2)
        return (tokens + update) * mask


@AGGREGATORS.register("temporal_conv1d")
class TemporalConv1dAggregator(_TokenAggregator):
    """Mean plus a projection of the valid-frame mean after two dilated temporal convolutions.

    The blocks have dilations 1 and 2 and read invalid frames as zeros. Holds ``3C**2 + 17C``
    parameters.
    """

    def __init__(
        self, *, channels: int, steps: int, positional_encoding: PositionalEncoding
    ) -> None:
        super().__init__(channels=channels, steps=steps, positional_encoding=positional_encoding)
        self.blocks = nn.ModuleList(_DilatedConvBlock(channels, dilation) for dilation in (1, 2))
        self.readout = nn.Sequential(
            nn.LayerNorm(channels), _zero_init(nn.Linear(channels, channels))
        )

    @override
    def _pool(
        self, tokens: torch.Tensor, encoding: torch.Tensor, valid: torch.Tensor
    ) -> torch.Tensor:
        state = (tokens + encoding) * valid.unsqueeze(-1)
        for block in self.blocks:
            state = block(state, valid)
        return _masked_mean(tokens, valid) + self.readout(_masked_mean(state, valid))


@AGGREGATORS.register("stack")
class StackAggregator(_MaskedAggregator):
    """Parameter-free stacking of the ``steps`` frame slots along channels (``steps * C``).

    Frame ``t`` fills channels ``t*C`` to ``(t+1)*C - 1``; invalid frames are zero. Shorter series
    fill the leading slots and leave the rest zero; longer ones are rejected. Slot position is the
    only temporal signal, so positional encodings other than ``none`` are rejected. With
    ``steps=1`` this is a single image.
    """

    def __init__(
        self, *, channels: int, steps: int, positional_encoding: PositionalEncoding
    ) -> None:
        if positional_encoding != "none":
            raise ValueError(
                f"StackAggregator encodes frame order by slot, so positional_encoding must be "
                f"'none', got {positional_encoding!r}"
            )
        super().__init__(channels=channels, steps=steps, positional_encoding=positional_encoding)
        self.out_channels = steps * channels

    @override
    def _aggregate(
        self, features: torch.Tensor, doy: torch.Tensor, valid: torch.Tensor
    ) -> torch.Tensor:
        steps = features.shape[1]
        if steps > self.steps:
            raise ValueError(f"StackAggregator has {self.steps} slots but got {steps} frames")
        return F.pad(features, (0, 0, 0, 0, 0, 0, 0, self.steps - steps)).flatten(1, 2)
