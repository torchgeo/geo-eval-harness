"""Native series encoding of Tessera (one embedding per pixel) and OlmoEarth (one map per frame)."""

import json
from collections.abc import Iterator
from functools import partial
from pathlib import Path

import pytest
import torch

from geo_eval_harness.bands import BandCompatibilityError, BandSpec
from geo_eval_harness.config.presets import build_model, load_model_preset
from geo_eval_harness.config.schema import ModelConfig
from geo_eval_harness.models import olmoearth, tessera
from geo_eval_harness.models._tessera import PixelStudent
from geo_eval_harness.temporal import SeriesEncoder

S1_BANDS = [
    BandSpec("s1_asc", "vv_asc", "VV_asc", -12.0, 3.3, -35.0, 33.0, unit="db"),
    BandSpec("s1_asc", "vh_asc", "VH_asc", -18.5, 3.5, -41.0, 28.0, unit="db"),
    BandSpec("s1_desc", "vv_desc", "VV_desc", -12.2, 3.4, -36.0, 29.0, unit="db"),
    BandSpec("s1_desc", "vh_desc", "VH_desc", -18.4, 3.3, -39.0, 18.0, unit="db"),
]


@pytest.fixture(autouse=True)
def bounded_cpu_threads() -> Iterator[None]:
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def tiny_tessera(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(0)
    monkeypatch.setattr(
        tessera,
        "load_student",
        lambda variant, checkpoint_path=None: PixelStudent(2, 1, 2, 16).eval(),
    )


def tessera_bands() -> list[BandSpec]:
    return [BandSpec("s2", name.lower(), name, 1000, 100, 0, 20000) for name in tessera.S2_BANDS]


def s2_series(batch: int, steps: int, height: int, width: int) -> torch.Tensor:
    mean = torch.tensor(tessera.S2_MEAN)[None, None, :, None, None]
    std = torch.tensor(tessera.S2_STD)[None, None, :, None, None]
    return (mean + std * torch.randn(batch, steps, 10, height, width)).clamp(min=1)


def encode(
    model: SeriesEncoder, frames: torch.Tensor, **dates: torch.Tensor | None
) -> torch.Tensor:
    with torch.no_grad():
        return model.encode_series(frames, **dates)


def test_tessera_single_observation_series_matches_the_snapshot(tiny_tessera: None) -> None:
    model = tessera.TesseraBenchModel(tessera_bands()).eval()
    assert isinstance(model, SeriesEncoder)
    assert model.supports_series
    assert model.fuses_time
    frames = s2_series(2, 3, 4, 5)
    doy = torch.tensor([[10, 100, 200], [20, 120, 300]])
    valid = torch.tensor([[False, True, False], [False, True, False]])
    out = encode(
        model, frames, doy=doy, year=torch.zeros_like(doy), frame_valid=valid, pixel_valid=None
    )
    assert out.shape == (2, 1, model.embed_dim, 4, 5)
    with torch.no_grad():
        snapshot = model._dense_features(model.normalize_inputs(frames[:, 1]), doy[:, 1])
    torch.testing.assert_close(out[:, 0], snapshot, atol=1e-5, rtol=1e-5)


def test_tessera_reads_only_valid_observations_with_their_dates(tiny_tessera: None) -> None:
    model = tessera.TesseraBenchModel(tessera_bands(), embedding_dim=64).eval()
    frames = s2_series(2, 5, 3, 4)
    doy = torch.tensor([[5, 60, 120, 180, 240], [30, 90, 150, 0, 0]])
    frame_valid = torch.tensor([[True, False, True, True, True], [True, True, True, False, False]])
    pixel_valid = torch.rand(2, 5, 3, 4) > 0.3
    pixel_valid[0, :, 0, 0] = False
    dates = {"doy": doy, "year": torch.zeros_like(doy), "frame_valid": frame_valid}
    out = encode(model, frames, **dates, pixel_valid=pixel_valid)
    assert out.shape == (2, 1, 64, 3, 4)
    assert out[0, 0, :, 0, 0].count_nonzero() == 0
    assert out[0, 0, :, 1, 1].count_nonzero() > 0

    hidden = ~(frame_valid[:, :, None, None] & pixel_valid)
    perturbed = frames.masked_fill(hidden[:, :, None], float("nan"))
    perturbed[0, 1] = 1e4
    torch.testing.assert_close(encode(model, perturbed, **dates, pixel_valid=pixel_valid), out)

    shifted = doy.clone()
    shifted[:, 0] += 3
    moved = encode(model, frames, **{**dates, "doy": shifted}, pixel_valid=pixel_valid)
    read = pixel_valid[:, 0] & frame_valid[:, 0, None, None]
    assert not torch.allclose(
        moved[:, 0].permute(0, 2, 3, 1)[read], out[:, 0].permute(0, 2, 3, 1)[read]
    )
    torch.testing.assert_close(
        moved[:, 0].permute(0, 2, 3, 1)[~read], out[:, 0].permute(0, 2, 3, 1)[~read]
    )

    with pytest.raises(ValueError, match="day of year"):
        encode(model, frames, **{**dates, "doy": torch.zeros_like(doy)}, pixel_valid=None)


def test_tessera_series_batches_bound_pixel_observations(tiny_tessera: None) -> None:
    model = tessera.TesseraBenchModel(tessera_bands(), batch_pixels=40).eval()
    shapes: list[tuple[int, ...]] = []
    model.backbone.s2_backbone.register_forward_pre_hook(
        lambda m, args: shapes.append(args[0].shape)
    )
    frames = s2_series(1, 11, 6, 7)
    doy = torch.arange(1, 12)[None] * 20
    out = encode(
        model,
        frames,
        doy=doy,
        year=torch.zeros_like(doy),
        frame_valid=torch.ones(1, 11, dtype=torch.bool),
        pixel_valid=None,
    )
    assert {shape[1] for shape in shapes} == {16}
    assert max(shape[0] * shape[1] for shape in shapes) <= 40
    assert sum(shape[0] for shape in shapes) == 42
    assert torch.isfinite(out).all()


def test_token_pattern_follows_upstream_sequence_bins() -> None:
    assert tessera.token_pattern(1) == [0] * 8
    assert tessera.token_pattern(5) == [0, 1, 2, 3, 4, 1, 3, 4]
    assert tessera.token_pattern(3) == [0, 1, 2, 0, 1, 2, 0, 1]
    assert tessera.token_pattern(16) == list(range(16))
    assert tessera.token_pattern(300) == torch.linspace(0, 299, 256).long().tolist()


def test_tessera_sentinel1_series_feed_the_s1_branch(tiny_tessera: None) -> None:
    bands = tessera_bands() + S1_BANDS
    with pytest.raises(BandCompatibilityError):
        tessera.TesseraBenchModel(bands)
    with pytest.raises(BandCompatibilityError, match="exactly VV and VH"):
        tessera.TesseraBenchModel(tessera_bands() + S1_BANDS[:1], sentinel1=True)
    with pytest.raises(BandCompatibilityError, match="needs Sentinel-1"):
        tessera.TesseraBenchModel(tessera_bands(), sentinel1=True)
    model = tessera.TesseraBenchModel(bands, sentinel1=True).eval()
    with pytest.raises(ValueError, match="S2 only"):
        model(torch.ones(1, 14, 2, 2))

    torch.manual_seed(1)
    s1 = -15 + 3 * torch.randn(1, 4, 4, 2, 3)
    frames = torch.cat([s2_series(1, 4, 2, 3), s1], dim=2)
    doy = torch.tensor([[10, 70, 130, 190]])
    frame_valid = torch.tensor([[True, True, False, True]])
    pixel_valid = torch.zeros(1, 4, 2, 3, dtype=torch.bool)
    dates = {"doy": doy, "year": torch.zeros_like(doy), "frame_valid": frame_valid}
    out = encode(model, frames, **dates, pixel_valid=pixel_valid)
    assert out[0, 0].abs().sum(dim=0).gt(0).all(), "S1 alone must encode every pixel"
    s2_only = tessera.TesseraBenchModel(tessera_bands()).eval()
    assert encode(s2_only, frames[:, :, :10], **dates, pixel_valid=pixel_valid).count_nonzero() == 0

    perturbed = frames.clone()
    perturbed[:, 2] = 7.0
    perturbed[:, :, :10] = float("nan")
    torch.testing.assert_close(encode(model, perturbed, **dates, pixel_valid=pixel_valid), out)
    missing = frames.clone()
    missing[:, 0, 10:12] = 0.0
    missing[:, 1, 12:14] = -30.0
    unread = frames.clone()
    unread[:, 0, 10:12] = 0.0
    unread[:, 1, 12:14] = -40.0
    torch.testing.assert_close(
        encode(model, missing, **dates, pixel_valid=pixel_valid),
        encode(model, unread, **dates, pixel_valid=pixel_valid),
    )
    changed = frames.clone()
    changed[:, 3, 12:14] += 2.0
    assert not torch.allclose(encode(model, changed, **dates, pixel_valid=pixel_valid), out)


def olmoearth_bands(*, sar: bool = False) -> list[BandSpec]:
    bands = [
        BandSpec("s2", name.lower(), name, 1500.0, 600.0, 0.0, 10000.0)
        for name in olmoearth.OLMOEARTH_S2_BANDS
    ]
    if sar:
        bands += [
            BandSpec("s1", "vv", "VV", -12.0, 3.3, -35.0, 33.0, unit="db"),
            BandSpec("s1", "vh", "VH", -18.5, 3.5, -41.0, 28.0, unit="db"),
        ]
    return bands


@pytest.fixture(params=["absolute", "rope_3d_mixed"], ids=["absolute", "rope"])
def tiny_olmoearth_encoder(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import olmoearth_pretrain_minimal

    modalities = ["sentinel2_l2a", "sentinel1"]
    encoder = {
        "supported_modality_names": modalities,
        "embedding_size": 16,
        "max_patch_size": 8,
        "min_patch_size": 1,
        "num_heads": 2,
        "mlp_ratio": 2.0,
        "depth": 2,
        "drop_path": 0.0,
        "max_sequence_length": 12,
        "position_encoding": request.param,
        "_CLASS_": "helios.nn.flexihelios.EncoderConfig",
    }
    decoder = {
        "supported_modality_names": modalities,
        "encoder_embedding_size": 16,
        "decoder_embedding_size": 16,
        "depth": 1,
        "mlp_ratio": 2.0,
        "num_heads": 2,
        "max_sequence_length": 12,
        "_CLASS_": "helios.nn.flexihelios.PredictorConfig",
    }
    config = {
        "model": {
            "encoder_config": encoder,
            "decoder_config": decoder,
            "_CLASS_": "helios.nn.latent_mim.LatentMIMConfig",
        },
        "train_module": {"masking_config": {"strategy_config": {"only_decode_modalities": []}}},
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    monkeypatch.setattr(olmoearth, "_fetch_checkpoint", lambda *_args: tmp_path)
    monkeypatch.setattr(
        olmoearth_pretrain_minimal,
        "load_model_from_path",
        partial(olmoearth_pretrain_minimal.load_model_from_path, load_weights=False),
    )
    torch.manual_seed(0)


def olmoearth_frames(batch: int, steps: int, size: int, *, sar: bool = False) -> torch.Tensor:
    frames = torch.rand(batch, steps, 12, size, size) * 3000.0
    if sar:
        frames = torch.cat([frames, -15 + 3 * torch.randn(batch, steps, 2, size, size)], dim=2)
    return frames


def last_block_grid(model: olmoearth.OlmoEarthBenchModel, images: torch.Tensor) -> torch.Tensor:
    """Return the per-frame segmentation tap: the last block's tokens on the patch grid."""
    tokens = []
    block = model.encoder_model.encoder.blocks[-1]
    handle = block.register_forward_hook(lambda m, args, out: tokens.append(out))
    try:
        with torch.no_grad():
            model.forward_patch_features(images)
    finally:
        handle.remove()
    return model.tokens_to_grid(tokens[-1])


def check_olmoearth_series(model: olmoearth.OlmoEarthBenchModel, size: int) -> None:
    """Shapes, per-frame parity, masking invariance, batch independence and date sensitivity."""
    assert isinstance(model, SeriesEncoder)
    model.eval()
    frames = olmoearth_frames(4, 4, size)
    doy = torch.tensor([[15, 100, 197, 300], [40, 130, 0, 0], [60, 160, 220, 280], [9, 99, 0, 0]])
    year = torch.tensor(
        [[2019, 2019, 2020, 2020], [2019, 2019, 0, 0], [2018] * 4, [2021, 2021, 0, 0]]
    )
    frame_valid = torch.tensor(
        [
            [True, False, True, True],
            [True, True, False, False],
            [True] * 4,
            [True, True, False, False],
        ]
    )
    pixel_valid = torch.ones(4, 4, size, size, dtype=torch.bool)
    pixel_valid[0, 3, : size // 2] = False
    pixel_valid[0, 3, size // 2, 0] = False
    dates = {"doy": doy, "year": year, "frame_valid": frame_valid}
    out = encode(model, frames, **dates, pixel_valid=pixel_valid)
    patches = -(-max(size, model.min_image_size or 0) // model.patch_size)
    assert out.shape == (4, 4, model.embed_dim, patches, patches)
    assert out[0, 1].count_nonzero() == 0
    assert out[1, 2:].count_nonzero() == 0
    assert out[0, 3, :, 0].count_nonzero() == 0
    assert out[0, 3, :, -1].abs().sum(dim=0).gt(0).all()

    single = encode(
        model,
        frames[:1, 2:3],
        doy=doy[:1, 2:3],
        year=year[:1, 2:3],
        frame_valid=frame_valid[:1, 2:3],
        pixel_valid=None,
    )
    torch.testing.assert_close(
        single[:, 0], last_block_grid(model, frames[:1, 2]), atol=1e-4, rtol=1e-4
    )

    perturbed = frames.masked_fill(
        ~(frame_valid[:, :, None, None] & pixel_valid)[:, :, None], float("nan")
    )
    torch.testing.assert_close(encode(model, perturbed, **dates, pixel_valid=pixel_valid), out)
    for row in range(4):
        alone = encode(
            model,
            frames[row : row + 1],
            **{key: value[row : row + 1] for key, value in dates.items()},
            pixel_valid=pixel_valid[row : row + 1],
        )
        torch.testing.assert_close(alone, out[row : row + 1], atol=1e-5, rtol=1e-5)

    moved = doy.clone()
    moved[2, 0] += 60
    shifted = encode(model, frames, **{**dates, "doy": moved}, pixel_valid=pixel_valid)
    assert not torch.allclose(shifted[2], out[2])
    torch.testing.assert_close(shifted[[0, 1, 3]], out[[0, 1, 3]])


def test_olmoearth_series_keeps_one_masked_map_per_frame(tiny_olmoearth_encoder: None) -> None:
    model = olmoearth.OlmoEarthBenchModel(olmoearth_bands(), patch_size=4, min_image_size=12)
    assert model.supports_series
    assert not model.fuses_time
    check_olmoearth_series(model, 10)
    with pytest.raises(ValueError, match="real date"):
        encode(
            model,
            olmoearth_frames(1, 1, 8),
            doy=torch.tensor([[0]]),
            year=torch.tensor([[2020]]),
            frame_valid=torch.tensor([[True]]),
            pixel_valid=None,
        )
    with pytest.raises(ValueError, match="time_steps"):
        encode(
            olmoearth.OlmoEarthBenchModel(olmoearth_bands(), time_steps=2),
            olmoearth_frames(1, 1, 8),
            doy=torch.tensor([[1]]),
            year=torch.tensor([[2020]]),
            frame_valid=torch.tensor([[True]]),
            pixel_valid=None,
        )


def test_olmoearth_patch_padding_never_revives_invalid_frames(tiny_olmoearth_encoder: None) -> None:
    model = olmoearth.OlmoEarthBenchModel(olmoearth_bands(), patch_size=4).eval()
    frames = olmoearth_frames(2, 3, 10)
    doy = torch.tensor([[50, 150, 0], [80, 160, 240]])
    year = torch.tensor([[2019, 2019, 0], [2019, 2019, 2019]])
    frame_valid = torch.tensor([[True, True, False], [True, True, True]])
    out = encode(model, frames, doy=doy, year=year, frame_valid=frame_valid, pixel_valid=None)
    assert out.shape == (2, 3, model.embed_dim, 3, 3)
    assert out[0, 2].count_nonzero() == 0
    unpadded = encode(
        model,
        frames[:1, :2],
        doy=doy[:1, :2],
        year=year[:1, :2],
        frame_valid=frame_valid[:1, :2],
        pixel_valid=None,
    )
    torch.testing.assert_close(out[:1, :2], unpadded, atol=1e-5, rtol=1e-5)


def test_olmoearth_optical_mask_leaves_sar_tokens_visible(tiny_olmoearth_encoder: None) -> None:
    model = olmoearth.OlmoEarthBenchModel(olmoearth_bands(sar=True), patch_size=4).eval()
    frames = olmoearth_frames(1, 2, 8, sar=True)
    doy = torch.tensor([[100, 200]])
    dates = {
        "doy": doy,
        "year": torch.full_like(doy, 2019),
        "frame_valid": torch.tensor([[True, True]]),
    }
    cloudy = torch.ones(1, 2, 8, 8, dtype=torch.bool)
    cloudy[:, 1] = False
    out = encode(model, frames, **dates, pixel_valid=cloudy)
    assert out[0, 1].abs().sum(dim=0).gt(0).all()
    perturbed = frames.clone()
    perturbed[:, 1, :12] = float("nan")
    torch.testing.assert_close(encode(model, perturbed, **dates, pixel_valid=cloudy), out)
    changed = frames.clone()
    changed[:, 1, 12:] += 1.0
    assert not torch.allclose(encode(model, changed, **dates, pixel_valid=cloudy)[0, 1], out[0, 1])


@pytest.mark.slow
@pytest.mark.parametrize(
    "preset", ["olmoearth_nano", "olmoearth_v1_2_nano", "olmoearth_v1_3_base_patch_tokens"]
)
def test_real_olmoearth_series(preset: str) -> None:
    preset_config = load_model_preset(ModelConfig(name=preset))
    model = build_model(preset_config, bands=olmoearth_bands(), normalization="model_native")
    check_olmoearth_series(model, 16)


@pytest.mark.slow
def test_real_tessera_series() -> None:
    model = tessera.TesseraBenchModel(tessera_bands(), variant="nano").eval()
    frames = s2_series(1, 6, 3, 3)
    doy = torch.tensor([[20, 80, 140, 200, 260, 320]])
    frame_valid = torch.tensor([[True, True, False, True, True, True]])
    pixel_valid = torch.rand(1, 6, 3, 3) > 0.2
    dates = {"doy": doy, "year": torch.zeros_like(doy), "frame_valid": frame_valid}
    out = encode(model, frames, **dates, pixel_valid=pixel_valid)
    assert out.shape == (1, 1, 128, 3, 3)
    perturbed = frames.masked_fill(~(frame_valid[:, :, None, None] & pixel_valid)[:, :, None], 0.5)
    torch.testing.assert_close(encode(model, perturbed, **dates, pixel_valid=pixel_valid), out)
    assert not torch.allclose(
        encode(model, frames, **{**dates, "doy": doy + 15}, pixel_valid=pixel_valid), out
    )
