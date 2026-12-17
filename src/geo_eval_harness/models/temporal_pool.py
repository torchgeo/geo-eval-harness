"""Learned temporal aggregation of per-date feature maps (L-TAE style).

A frozen single-date backbone encodes each date of a series on its own. Instead of averaging the
per-date feature maps, :class:`TemporalAttentionPool` learns, per pixel, how much each date
counts. It follows the lightweight temporal attention encoder of Garnot & Landrieu (2020,
arXiv:2007.00586), used by U-TAE on PASTIS: a learned master query per head attends over the
dates, keys come from the normalised features plus a sinusoidal encoding of the acquisition day,
and each head pools its own slice of the channels.

The value path is the raw feature map, so the module stays a weighting of the backbone's own
features. Key projections start at zero, which makes the attention uniform: at initialisation
the module equals mean pooling over valid dates.
"""

import math
from typing import override

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

#: Reference date of the day counts, 2018-09-01, the start of the PASTIS season (as in U-TAE).
_REFERENCE_YEAR, _REFERENCE_DAY_OF_YEAR = 2018, 243
#: Days before the first of each month in a non-leap year.
_CUMULATIVE_DAYS = (0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334)


def days_since_reference(timestamps: torch.Tensor) -> torch.Tensor:
    """Turn ``(..., 3)`` ``(day, month - 1, year)`` timestamps into days since 2018-09-01.

    Leap days are ignored; the result feeds a positional encoding, not a calendar.
    """
    day, month, year = timestamps.long().unbind(-1)
    cumulative = torch.tensor(_CUMULATIVE_DAYS, device=timestamps.device)
    day_of_year = cumulative[month.clamp(0, 11)] + day - 1
    return (year - _REFERENCE_YEAR) * 365 + day_of_year - _REFERENCE_DAY_OF_YEAR


def _sinusoid(days: torch.Tensor, dim: int, period: float = 1000.0) -> torch.Tensor:
    """Return the ``(..., dim)`` sinusoidal encoding of ``days`` (L-TAE uses ``T = 1000``)."""
    half = dim // 2
    freq = period ** (-torch.arange(half, device=days.device, dtype=torch.float32) / half)
    angle = days.float()[..., None] * freq
    return torch.cat([angle.sin(), angle.cos()], dim=-1)


# Larger series are pooled in row chunks, recomputed in backward, to bound activation memory.
_CHUNK_ELEMENTS = 2**28


class TemporalAttentionPool(nn.Module):
    """Pool a ``(B, T, C, H, W)`` series to ``(B, C, H, W)`` with per-pixel learned attention.

    Args:
        channels: Feature channels ``C``.
        n_head: Attention heads; each pools ``C / n_head`` channels. Reduced to the largest
            divisor of ``C`` not above the request.
        d_k: Key and query width per head.
        d_pos: Width of the sinusoidal date encoding.
    """

    def __init__(self, channels: int, n_head: int = 16, d_k: int = 8, d_pos: int = 32) -> None:
        super().__init__()
        n_head = max(h for h in range(1, n_head + 1) if channels % h == 0)
        self.channels, self.n_head, self.d_k, self.d_pos = channels, n_head, d_k, d_pos
        self.norm = nn.LayerNorm(channels)
        self.key = nn.Linear(channels, n_head * d_k)
        self.key_pos = nn.Linear(d_pos, n_head * d_k, bias=False)
        self.query = nn.Parameter(torch.randn(n_head, d_k) * d_k**-0.5)
        for weight in (self.key.weight, self.key.bias, self.key_pos.weight):
            nn.init.zeros_(weight)

    def attention(self, x: torch.Tensor, valid: torch.Tensor, days: torch.Tensor) -> torch.Tensor:
        """Return ``(B, H, W, T, n_head)`` attention weights over the valid dates."""
        tokens = x.permute(0, 3, 4, 1, 2)  # B, H, W, T, C
        keys = self.key(self.norm(tokens))
        keys = keys + self.key_pos(_sinusoid(days, self.d_pos).to(keys.dtype))[:, None, None]
        keys = keys.unflatten(-1, (self.n_head, self.d_k))
        scores = (keys * self.query.to(keys.dtype)).sum(-1).float() / math.sqrt(self.d_k)
        scores = scores.masked_fill(~valid[:, None, None, :, None], float("-inf"))
        return scores.softmax(dim=3)

    @override
    def forward(self, x: torch.Tensor, valid: torch.Tensor, days: torch.Tensor) -> torch.Tensor:
        """Pool ``x`` ``(B, T, C, H, W)`` over its ``valid`` ``(B, T)`` dates.

        ``days`` ``(B, T)`` are the dates' days since the reference; padding entries are ignored.
        """
        rows = max(1, _CHUNK_ELEMENTS // max(1, x[:, :, :, :1].numel()))
        if rows >= x.shape[3]:
            return self._pool(x, valid, days)
        chunks = []
        for chunk in x.split(rows, dim=3):
            if torch.is_grad_enabled():
                chunks.append(checkpoint(self._pool, chunk, valid, days, use_reentrant=False))
            else:
                chunks.append(self._pool(chunk, valid, days))
        return torch.cat(chunks, dim=2)

    def _pool(self, x: torch.Tensor, valid: torch.Tensor, days: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = x.shape
        attn = self.attention(x, valid, days).to(x.dtype)  # B, H, W, T, heads
        values = x.view(b, t, self.n_head, c // self.n_head, h, w)
        weights = attn.permute(0, 3, 4, 1, 2)[:, :, :, None]  # B, T, heads, 1, H, W
        return (values * weights).sum(dim=1).reshape(b, c, h, w)


class TemporalHead(nn.Module):
    """Pool each layer of a dated series with its own :class:`TemporalAttentionPool`, then decode.

    Called as ``head([*layers, meta], input_h, input_w)``: every layer is ``(B, T, C, H, W)`` and
    ``meta`` is ``(B, T, 2)`` with the valid flag and the day count of each date slot.
    """

    def __init__(self, channels_list: list[int], head: nn.Module, **pool_kwargs: int) -> None:
        super().__init__()
        self.pools = nn.ModuleList(TemporalAttentionPool(c, **pool_kwargs) for c in channels_list)
        self.head = head
        self.min_train_batch_size = int(getattr(head, "min_train_batch_size", 1))

    @override
    def forward(self, features: list[torch.Tensor], input_h: int, input_w: int) -> torch.Tensor:
        """Pool every layer over its valid dates, then decode logits at ``input_h x input_w``."""
        *layers, meta = features
        if len(layers) != len(self.pools):
            raise ValueError(f"Expected {len(self.pools)} layers and a meta tensor.")
        valid, days = meta[..., 0] > 0.5, meta[..., 1].float()
        pooled = [pool(f, valid, days) for pool, f in zip(self.pools, layers, strict=True)]
        return self.head(pooled, input_h, input_w)
