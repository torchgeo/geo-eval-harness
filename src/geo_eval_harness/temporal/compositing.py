"""Compositors registered in :data:`~geo_eval_harness.temporal.registry.COMPOSITORS`.

Each factory is called as ``factory(steps=None)``; only ``even`` takes ``steps``. Calendar
composites fold every observation onto one calendar year by month, so a series spanning
September 2018 to November 2019 yields one September slot holding both Septembers.
"""

from collections import Counter
from datetime import date, timedelta
from typing import Literal

import torch

from geo_eval_harness.temporal.registry import COMPOSITORS, Compositor
from geo_eval_harness.temporal.series import TemporalSeries

#: Months per composite period.
_PERIOD_MONTHS: dict[str, int] = {"month": 1, "quarter": 3, "year": 12}

#: Day of year ``single_date`` prefers on ties (mid-July, the peak of the growing season).
_SINGLE_DATE_TARGET_DOY = 196

#: Non-leap reference year for mid-period days and for valid frames that carry no year.
_REFERENCE_YEAR = 2001


def _observed(series: TemporalSeries) -> torch.Tensor:
    """Return ``(T, H, W)`` bool: which pixels of which frames hold a valid observation."""
    steps, _, height, width = series.frames.shape
    valid = series.frame_valid.view(steps, 1, 1).expand(steps, height, width)
    if series.pixel_valid is not None:
        valid = valid & series.pixel_valid
    return valid


def _month(doy: int, year: int) -> int:
    """Return the calendar month (1-12) of ``doy`` in ``year``."""
    start = date(year if year > 0 else _REFERENCE_YEAR, 1, 1)
    return (start + timedelta(days=doy - 1)).month


def _mid_period_doy(period: int, months: int) -> int:
    """Return the middle day of year of the ``period``-th span of ``months`` months."""
    first = date(_REFERENCE_YEAR, period * months + 1, 1)
    next_month = (period + 1) * months + 1
    after = (
        date(_REFERENCE_YEAR + 1, 1, 1) if next_month > 12 else date(_REFERENCE_YEAR, next_month, 1)
    )
    return first.timetuple().tm_yday + (after - first).days // 2


def _modal_year(years: list[int]) -> int:
    """Return the most common year, the earliest on ties, or ``0`` for an empty list."""
    if not years:
        return 0
    counts = Counter(years)
    return min(counts, key=lambda year: (-counts[year], year))


def _empty_frame(series: TemporalSeries) -> TemporalSeries:
    """Return a one-frame series holding a single invalid zero frame."""
    return TemporalSeries(
        frames=series.frames.new_zeros((1, *series.frames.shape[1:])),
        doy=torch.zeros(1, dtype=torch.long),
        year=torch.zeros(1, dtype=torch.long),
        frame_valid=torch.zeros(1, dtype=torch.bool),
        mask=series.mask,
        pixel_valid=None
        if series.pixel_valid is None
        else torch.zeros((1, *series.pixel_valid.shape[1:]), dtype=torch.bool),
    )


class IdentityCompositor:
    """Return the series unchanged: every acquisition, in calendar order."""

    def __call__(self, series: TemporalSeries) -> TemporalSeries:
        """Return ``series``."""
        return series


class CalendarCompositor:
    """Average valid observations per calendar month, quarter, or year.

    Output frame ``p`` holds the per-pixel mean of the valid observations whose calendar month
    falls in period ``p``, irrespective of year. Its ``doy`` is the middle day of the period
    (in a non-leap year) and its ``year`` is the most common year among its contributing frames
    (the earliest on ties, ``0`` when none). Periods without any valid observation are invalid
    zero frames. ``pixel_valid``, when the input carries it, marks pixels with at least one
    contributing observation.

    Args:
        period: ``"month"`` (12 frames), ``"quarter"`` (4), or ``"year"`` (1).
    """

    def __init__(self, period: Literal["month", "quarter", "year"]) -> None:
        self.months = _PERIOD_MONTHS[period]

    @property
    def periods(self) -> int:
        """Return the number of output frames."""
        return 12 // self.months

    def __call__(self, series: TemporalSeries) -> TemporalSeries:
        """Return one composite frame per period, in calendar order."""
        observed = _observed(series)
        frame_period = [
            (_month(int(d), int(y)) - 1) // self.months
            for d, y in zip(series.doy.tolist(), series.year.tolist(), strict=True)
        ]
        frames, covered, years = [], [], []
        for period in range(self.periods):
            members = [t for t, p in enumerate(frame_period) if p == period]
            weight = observed[members].unsqueeze(1).to(series.frames.dtype)
            total = (series.frames[members] * weight).sum(0)
            count = weight.sum(0)
            frames.append(total / count.clamp(min=1))
            covered.append(count[0] > 0)
            contributing = [int(series.year[t]) for t in members if observed[t].any()]
            years.append(_modal_year(contributing))
        pixel_valid = torch.stack(covered)
        return TemporalSeries(
            frames=torch.stack(frames),
            doy=torch.tensor(
                [_mid_period_doy(p, self.months) for p in range(self.periods)], dtype=torch.long
            ),
            year=torch.tensor(years, dtype=torch.long),
            frame_valid=pixel_valid.flatten(1).any(1),
            mask=series.mask,
            pixel_valid=pixel_valid if series.pixel_valid is not None else None,
        )


class SingleDateCompositor:
    """Keep the one frame with the most valid pixels.

    Ties go to the frame closest to day of year 196, then to the earliest frame. A series
    without any valid observation yields one invalid zero frame.
    """

    def __call__(self, series: TemporalSeries) -> TemporalSeries:
        """Return the selected frame as a one-frame series."""
        valid_pixels = _observed(series).flatten(1).sum(1).tolist()
        if not series.steps or max(valid_pixels) == 0:
            return _empty_frame(series)
        doy = series.doy.tolist()
        best = min(
            range(series.steps),
            key=lambda t: (-valid_pixels[t], abs(doy[t] - _SINGLE_DATE_TARGET_DOY), t),
        )
        return _select(series, [best])


class EvenCompositor:
    """Keep ``steps`` evenly spaced frames among the frames holding a valid observation.

    The selection matches GeoBench V2's ``num_time_steps`` sampling (indices ``int(i * n / steps)``
    of ``n`` frames), so on fully valid series this compositor and the ``time_steps`` path select
    the same frames of the schedule sensor. Channels of other sensors can differ: series datasets
    align them to the schedule by nearest date, whereas GeoBench V2 subsamples each sensor on its
    own schedule.
    Series with fewer than ``steps`` valid frames are padded at the front with invalid zero
    frames, as GeoBench V2 pads them.

    Args:
        steps: Number of output frames.
    """

    def __init__(self, steps: int) -> None:
        if steps < 1:
            raise ValueError(f"even input configuration needs steps >= 1, got {steps}")
        self.steps = steps

    def __call__(self, series: TemporalSeries) -> TemporalSeries:
        """Return the evenly spaced frames, front-padded to ``steps``."""
        valid = _observed(series).flatten(1).any(1).nonzero().flatten().tolist()
        if len(valid) < self.steps:
            return _select(series, valid, pad=self.steps - len(valid))
        step = len(valid) / self.steps
        return _select(series, [valid[int(i * step)] for i in range(self.steps)])


def _select(series: TemporalSeries, indices: list[int], *, pad: int = 0) -> TemporalSeries:
    """Return frames ``indices`` of ``series``, preceded by ``pad`` invalid zero frames."""
    index = torch.tensor(indices, dtype=torch.long)

    def take(value: torch.Tensor) -> torch.Tensor:
        picked = value[index]
        return torch.cat([picked.new_zeros((pad, *picked.shape[1:])), picked])

    return TemporalSeries(
        frames=take(series.frames),
        doy=take(series.doy),
        year=take(series.year),
        frame_valid=take(series.frame_valid),
        mask=series.mask,
        pixel_valid=None if series.pixel_valid is None else take(series.pixel_valid),
    )


def _reject_steps(name: str, steps: int | None) -> None:
    if steps is not None:
        raise ValueError(f"{name} input configuration takes no steps, got {steps}")


@COMPOSITORS.register("every_acquisition")
def _every_acquisition(steps: int | None = None) -> Compositor:
    _reject_steps("every_acquisition", steps)
    return IdentityCompositor()


@COMPOSITORS.register("monthly")
def _monthly(steps: int | None = None) -> Compositor:
    _reject_steps("monthly", steps)
    return CalendarCompositor("month")


@COMPOSITORS.register("quarterly")
def _quarterly(steps: int | None = None) -> Compositor:
    _reject_steps("quarterly", steps)
    return CalendarCompositor("quarter")


@COMPOSITORS.register("annual")
def _annual(steps: int | None = None) -> Compositor:
    _reject_steps("annual", steps)
    return CalendarCompositor("year")


@COMPOSITORS.register("single_date")
def _single_date(steps: int | None = None) -> Compositor:
    _reject_steps("single_date", steps)
    return SingleDateCompositor()


@COMPOSITORS.register("even")
def _even(steps: int | None = None) -> Compositor:
    if steps is None:
        raise ValueError("even input configuration needs steps")
    return EvenCompositor(steps)
