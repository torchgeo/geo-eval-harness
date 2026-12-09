from datetime import date

import pytest
import torch

from geo_eval_harness.temporal import COMPOSITORS, TemporalSeries


def _series(
    dates: list[date],
    values: list[float],
    *,
    frame_valid: list[bool] | None = None,
    pixel_valid: torch.Tensor | None = None,
) -> TemporalSeries:
    steps = len(dates)
    return TemporalSeries(
        frames=torch.tensor(values).view(steps, 1, 1, 1).expand(steps, 2, 2, 2).clone(),
        doy=torch.tensor([d.timetuple().tm_yday for d in dates]),
        year=torch.tensor([d.year for d in dates]),
        frame_valid=torch.tensor(frame_valid or [True] * steps),
        mask=torch.zeros(2, 2, dtype=torch.long),
        pixel_valid=pixel_valid,
    )


def test_registry_names_match_input_configurations():
    assert set(COMPOSITORS.names()) == {
        "every_acquisition",
        "monthly",
        "quarterly",
        "annual",
        "single_date",
        "even",
    }
    with pytest.raises(ValueError, match="steps"):
        COMPOSITORS.build("even")
    with pytest.raises(ValueError, match="no steps"):
        COMPOSITORS.build("monthly", steps=4)


def test_monthly_folds_years_onto_one_calendar_and_flags_empty_months():
    series = _series(
        [date(2018, 9, 5), date(2018, 9, 25), date(2018, 12, 31), date(2019, 9, 10)],
        [1.0, 3.0, 7.0, 8.0],
    )
    out = COMPOSITORS.build("monthly")(series)
    assert out.steps == 12
    assert out.frames[8].unique().tolist() == [4.0]
    assert out.year[8] == 2018
    assert out.frames[11].unique().tolist() == [7.0]
    assert out.doy.tolist() == [16, 46, 75, 106, 136, 167, 197, 228, 259, 289, 320, 350]
    assert out.frame_valid.tolist() == [False] * 8 + [True, False, False, True]
    assert out.frames[0].abs().sum() == 0
    assert out.year[0] == 0
    assert out.pixel_valid is None


def test_composites_exclude_invalid_pixels_and_frames():
    pixel_valid = torch.ones(3, 2, 2, dtype=torch.bool)
    pixel_valid[1, 0, 0] = False
    pixel_valid[0, 1, 1] = False
    pixel_valid[1, 1, 1] = False
    series = _series(
        [date(2019, 1, 3), date(2019, 2, 10), date(2019, 3, 1)],
        [2.0, 6.0, 100.0],
        frame_valid=[True, True, False],
        pixel_valid=pixel_valid,
    )
    out = COMPOSITORS.build("quarterly")(series)
    assert out.steps == 4
    first = out.frames[0, 0]
    # The invalid third frame (100) never contributes; each pixel averages its valid frames.
    assert first.tolist() == [[2.0, 4.0], [4.0, 0.0]]
    assert out.pixel_valid is not None
    assert out.pixel_valid[0].tolist() == [[True, True], [True, False]]
    assert out.frame_valid.tolist() == [True, False, False, False]


def test_single_date_prefers_most_valid_pixels_then_mid_july_then_earliest():
    dates = [date(2019, 4, 1), date(2019, 7, 10), date(2019, 7, 20), date(2019, 7, 15)]
    pixel_valid = torch.ones(4, 2, 2, dtype=torch.bool)
    pixel_valid[3, 0, 0] = False
    series = _series(dates, [1.0, 2.0, 3.0, 4.0], pixel_valid=pixel_valid)
    out = COMPOSITORS.build("single_date")(series)
    # 10 and 20 July are both 5 days from day 196 (15 July), so the earlier wins.
    assert out.frames.unique().tolist() == [2.0]
    assert out.doy.tolist() == [191]
    empty = _series(dates[:2], [1.0, 2.0], frame_valid=[False, False])
    none = COMPOSITORS.build("single_date")(empty)
    assert none.frame_valid.tolist() == [False]
    assert none.frames.abs().sum() == 0


def test_even_spaces_over_valid_frames_and_front_pads_short_series():
    dates = [date(2019, 1, 1 + i) for i in range(7)]
    valid = [True, True, False, True, True, True, True]
    series = _series(dates, [float(i) for i in range(7)], frame_valid=valid)
    out = COMPOSITORS.build("even", steps=3)(series)
    # Valid frames 0,1,3,4,5,6 -> upstream indices int(i * 6 / 3) = 0, 2, 4.
    assert out.frames[:, 0, 0, 0].tolist() == [0.0, 3.0, 5.0]
    padded = COMPOSITORS.build("even", steps=8)(series)
    assert padded.frame_valid.tolist() == [False, False] + [True] * 6
    assert padded.doy[:2].tolist() == [0, 0]
    assert padded.frames[:2].abs().sum() == 0
    assert padded.frames[2:, 0, 0, 0].tolist() == [0.0, 1.0, 3.0, 4.0, 5.0, 6.0]


def test_every_acquisition_is_identity():
    series = _series([date(2019, 1, 1), date(2019, 6, 1)], [1.0, 2.0])
    assert COMPOSITORS.build("every_acquisition")(series) is series
