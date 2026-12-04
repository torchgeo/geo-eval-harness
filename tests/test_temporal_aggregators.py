import pytest
import torch

from geo_eval_harness.temporal import AGGREGATORS
from geo_eval_harness.temporal import aggregators as aggregators_module
from geo_eval_harness.temporal.positional import POSITIONAL_ENCODINGS, TemporalPositionalEncoding

CHANNELS = 8
STEPS = 5
NAMES = AGGREGATORS.names()
NON_PARAMETRIC = {"mean", "max", "mean_max", "mean_std", "stack"}
ORDER_AGNOSTIC = {"mean", "max", "mean_max", "mean_std", "mean_mlp"}
WITHOUT_POSITIONAL = ORDER_AGNOSTIC | {"stack"}
ORDER_AWARE = tuple(name for name in NAMES if name not in WITHOUT_POSITIONAL)
OUT_CHANNELS = {"mean_max": 2 * CHANNELS, "mean_std": 2 * CHANNELS, "stack": STEPS * CHANNELS}


def _build(name, positional_encoding="none", steps=STEPS):
    return AGGREGATORS.build(
        name, channels=CHANNELS, steps=steps, positional_encoding=positional_encoding
    )


def _perturb(module):
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.5)
    return module


def _inputs(steps=STEPS):
    generator = torch.Generator().manual_seed(0)
    features = torch.randn(3, steps, CHANNELS, 3, 2, generator=generator)
    doy = torch.randint(1, 366, (3, steps), generator=generator)
    frame_valid = torch.ones(3, steps, dtype=torch.bool)
    frame_valid[1, 1] = frame_valid[1, -1] = False
    frame_valid[2] = False
    doy[~frame_valid] = 0
    return features, doy, frame_valid


def test_registry_covers_every_family():
    assert set(NAMES) == ORDER_AGNOSTIC | {
        "concat_linear",
        "concat_mlp",
        "attn_pool",
        "ltae",
        "temporal_transformer",
        "temporal_conv1d",
        "stack",
    }


@pytest.mark.parametrize("name", NAMES)
def test_output_shape_and_invalid_frames_are_ignored(name):
    aggregator = _perturb(_build(name))
    features, doy, frame_valid = _inputs()
    output = aggregator(features, doy=doy, frame_valid=frame_valid)
    assert aggregator.out_channels == OUT_CHANNELS.get(name, CHANNELS)
    assert output.shape == (3, aggregator.out_channels, 3, 2)
    assert output.isfinite().all()
    assert not output[2].any()

    corrupted, corrupted_doy = features.clone(), doy.clone()
    corrupted[~frame_valid] = torch.nan
    corrupted_doy[~frame_valid] = 200
    replay = aggregator(corrupted, doy=corrupted_doy, frame_valid=frame_valid)
    torch.testing.assert_close(replay, output, rtol=0, atol=0)


@pytest.mark.parametrize("name", NAMES)
def test_gradients_are_finite_and_reach_parameters(name):
    aggregator = _build(name)
    features, doy, frame_valid = _inputs()
    features.requires_grad_(True)
    aggregator(features, doy=doy, frame_valid=frame_valid).square().sum().backward()
    assert features.grad is not None
    assert features.grad.isfinite().all()
    assert not features.grad[~frame_valid].any()
    gradients = [parameter.grad for parameter in aggregator.parameters()]
    assert all(grad is not None and grad.isfinite().all() for grad in gradients)
    assert bool(gradients) == (name not in NON_PARAMETRIC)
    assert not gradients or any(grad.any() for grad in gradients)


@pytest.mark.parametrize(("name", "legacy"), [("mean", torch.mean), ("max", torch.amax)])
def test_mean_and_max_match_legacy_pooling_when_all_frames_are_valid(name, legacy):
    features, doy, _ = _inputs()
    frame_valid = torch.ones(3, STEPS, dtype=torch.bool)
    output = _build(name)(features, doy=doy, frame_valid=frame_valid)
    torch.testing.assert_close(output, legacy(features, dim=1))


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("positional_encoding", POSITIONAL_ENCODINGS)
def test_positional_encodings_are_accepted_only_by_order_aware_aggregators(
    name, positional_encoding
):
    if name in WITHOUT_POSITIONAL and positional_encoding != "none":
        with pytest.raises(ValueError, match="positional_encoding must be 'none'"):
            _build(name, positional_encoding)
    else:
        assert _build(name, positional_encoding).out_channels > 0


@pytest.mark.parametrize("name", ORDER_AWARE)
def test_order_aware_aggregators_reject_unknown_positional_encoding(name):
    with pytest.raises(ValueError, match="Unknown positional encoding 'month'"):
        _build(name, "month")


@pytest.mark.parametrize(
    ("name", "positional_encoding"),
    [("mean", "none")] + [(name, "seq_index") for name in ORDER_AWARE],
)
def test_permuting_valid_frames_changes_output_only_with_sequence_index(name, positional_encoding):
    aggregator = _perturb(_build(name, positional_encoding))
    features, doy, _ = _inputs()
    frame_valid = torch.ones(3, STEPS, dtype=torch.bool)
    order = torch.tensor([3, 0, 4, 1, 2])
    output = aggregator(features, doy=doy, frame_valid=frame_valid)
    permuted = aggregator(features[:, order], doy=doy[:, order], frame_valid=frame_valid)
    if name == "mean":
        torch.testing.assert_close(permuted, output)
    else:
        assert not torch.allclose(permuted, output)


@pytest.mark.parametrize("name", ["concat_linear", "concat_mlp", "stack"])
def test_slot_concatenation_pads_short_series_and_rejects_long_ones(name):
    aggregator = _perturb(_build(name, steps=STEPS + 1))
    features, doy, frame_valid = _inputs()
    padded = aggregator(
        torch.cat([features, torch.randn(3, 1, CHANNELS, 3, 2)], dim=1),
        doy=torch.cat([doy, torch.zeros(3, 1, dtype=torch.long)], dim=1),
        frame_valid=torch.cat([frame_valid, torch.zeros(3, 1, dtype=torch.bool)], dim=1),
    )
    output = aggregator(features, doy=doy, frame_valid=frame_valid)
    torch.testing.assert_close(output, padded, rtol=0, atol=0)
    with pytest.raises(ValueError, match="slots"):
        _build(name, steps=STEPS - 1)(features, doy=doy, frame_valid=frame_valid)


def test_stack_lays_frames_out_along_channels_with_invalid_frames_zeroed():
    features, doy, frame_valid = _inputs()
    output = _build("stack")(features, doy=doy, frame_valid=frame_valid)
    expected = (features * frame_valid[:, :, None, None, None]).flatten(1, 2)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    single = _build("stack", steps=1)(
        features[:, :1], doy=doy[:, :1], frame_valid=frame_valid[:, :1]
    )
    torch.testing.assert_close(single, features[:, 0] * frame_valid[:, :1, None, None])


@pytest.mark.parametrize("name", ["attn_pool", "temporal_transformer"])
def test_chunked_pooling_matches_a_single_chunk(name, monkeypatch):
    aggregator = _perturb(_build(name, "sinusoidal_doy"))
    features, doy, frame_valid = _inputs()
    whole = aggregator(features, doy=doy, frame_valid=frame_valid)
    monkeypatch.setattr(aggregators_module, "_TOKEN_CHUNK_BUDGET", 1)
    chunked = aggregator(features, doy=doy, frame_valid=frame_valid)
    torch.testing.assert_close(chunked, whole)


def test_capacity_control_sits_between_the_attention_pools():
    def count(name):
        return sum(parameter.numel() for parameter in _build(name).parameters())

    assert count("attn_pool") < count("mean_mlp") < count("ltae")


def test_day_of_year_encoding_wraps_the_year_and_zeroes_padding():
    encoding = TemporalPositionalEncoding(CHANNELS, "sinusoidal_doy")
    doy = torch.tensor([[1, 366, 183, 0]])
    values = encoding(doy, torch.tensor([[True, True, True, True]]))
    assert (values[0, 0] - values[0, 1]).abs().max() < 0.3
    assert (values[0, 0] - values[0, 2]).abs().max() > 1.0
    assert not values[0, 3].any()
