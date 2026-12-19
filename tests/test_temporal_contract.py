import pytest
import torch
from pydantic import ValidationError

from geo_eval_harness.config.run import validate_run_config
from geo_eval_harness.config.schema import TemporalConfig
from geo_eval_harness.results import TEMPORAL_COLS, TemporalResult, temporal_setup_columns
from geo_eval_harness.temporal import Registry, TemporalSeries, collate_series


def _series(steps: int, *, pixels: bool = False) -> TemporalSeries:
    return TemporalSeries(
        frames=torch.ones(steps, 2, 4, 4),
        doy=torch.arange(1, steps + 1),
        year=torch.full((steps,), 2019),
        frame_valid=torch.ones(steps, dtype=torch.bool),
        mask=torch.zeros(4, 4, dtype=torch.long),
        pixel_valid=torch.ones(steps, 4, 4, dtype=torch.bool) if pixels else None,
    )


def test_series_rejects_misaligned_dates():
    with pytest.raises(ValueError, match="doy"):
        TemporalSeries(
            frames=torch.ones(3, 2, 4, 4),
            doy=torch.arange(2),
            year=torch.zeros(3, dtype=torch.long),
            frame_valid=torch.ones(3, dtype=torch.bool),
            mask=torch.zeros(4, 4, dtype=torch.long),
        )


def test_collate_pads_short_series_with_invalid_frames():
    batch = collate_series([_series(3, pixels=True), _series(1, pixels=True)])
    assert batch.frames.shape == (2, 3, 2, 4, 4)
    assert batch.frame_valid.tolist() == [[True, True, True], [True, False, False]]
    assert batch.doy[1].tolist() == [1, 0, 0]
    assert batch.frames[1, 1:].abs().sum() == 0
    assert batch.pixel_valid is not None
    assert not batch.pixel_valid[1, 1:].any()


def test_collate_rejects_mixed_pixel_validity():
    with pytest.raises(ValueError, match="pixel_valid"):
        collate_series([_series(2, pixels=True), _series(2)])


def test_registry_builds_registered_factory_and_rejects_unknown():
    registry: Registry[int] = Registry("toy", "geo_eval_harness.temporal.series")
    registry.register("double")(lambda value: 2 * value)
    assert registry.build("double", value=3) == 6
    assert "double" in registry
    with pytest.raises(ValueError, match="already registered"):
        registry.register("double")(lambda value: value)
    with pytest.raises(ValueError, match="Unknown toy 'half'"):
        registry.build("half")


def test_even_input_requires_steps():
    assert TemporalConfig(input_config="even", steps=12).steps == 12
    with pytest.raises(ValidationError, match=r"temporal\.steps"):
        TemporalConfig(input_config="even")
    with pytest.raises(ValidationError, match=r"temporal\.steps"):
        TemporalConfig(input_config="monthly", steps=12)


def test_temporal_section_excludes_legacy_time_steps():
    base = {"model": {"name": "rcf"}, "datasets": ["pastis"], "temporal": {}}
    assert validate_run_config(base).temporal == TemporalConfig()
    with pytest.raises(ValidationError, match="time_steps"):
        validate_run_config(base | {"input": {"time_steps": 6}})


def test_temporal_setup_columns_cover_every_axis():
    cells = temporal_setup_columns(TemporalConfig(input_config="even", steps=12, label_ratio=0.3))
    assert tuple(cells) == TEMPORAL_COLS
    assert set(TEMPORAL_COLS) <= set(TemporalResult.__dataclass_fields__)
    assert cells["decoder_widths"] == "128-256-512"
    assert cells["label_ratio"] == "0.3"
    assert cells["temporal_steps"] == "12"
    assert temporal_setup_columns(TemporalConfig())["temporal_steps"] is None
