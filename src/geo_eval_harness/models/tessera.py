"""Checkpoint-faithful Tessera V2 students for S2 snapshots and S2/S1 pixel time series."""

import logging
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Literal, override

import numpy as np
import torch
from torch import nn

from geo_eval_harness.bands import BandCompatibilityError, BandSpec
from geo_eval_harness.errors import UnsupportedNormalizationError
from geo_eval_harness.hub import fetch_pinned_file, load_checksums

from ._band_mapping import (
    SAR_ORBIT_SENSORS,
    BandMappingPolicy,
    map_to_model_bands,
    sar_polarization,
)
from ._hub_helpers import parameters_train, run_in_chunks
from ._input_units import InputUnit, detect_input_unit, to_s2_dn
from ._tessera import PixelStudent
from .interface import BenchModel

logger = logging.getLogger(__name__)

SOURCE_REVISION = "e368539f7c4711e5f16fdd09801573830e34baf9"
S2_BANDS = ("B04", "B02", "B03", "B08", "B8A", "B05", "B06", "B07", "B11", "B12")
# Average-pooled copies of the pixel map, coarse-to-fine, at the strides pyramid backbones give.
PYRAMID_STRIDES = (32, 16, 8, 4)
PYRAMID_LAYERS = tuple(f"pyramid.s{stride}" for stride in PYRAMID_STRIDES)
S2_MEAN = (
    1633.0042,
    1341.1090,
    1539.5536,
    3054.8269,
    3117.4658,
    2004.1648,
    2694.7275,
    2945.1504,
    2266.6079,
    1657.3094,
)
S2_STD = (
    1999.4603,
    2014.7549,
    1929.2201,
    1754.2493,
    1649.9807,
    1936.8988,
    1748.6041,
    1708.6991,
    1207.5250,
    1108.6046,
)
# Upstream student Sentinel-1 statistics (tessera_infer_v2/student/model.py at SOURCE_REVISION) per
# orbit direction, in Tessera's int16 storage units (2 * dB + 50) * 200 of VV and VH backscatter.
S1_ASC_MEAN = (5909.3921, 3405.0322)
S1_ASC_STD = (1507.1750, 1531.2615)
S1_DESC_MEAN = (5816.1382, 3277.7576)
S1_DESC_STD = (1554.6475, 1546.4733)
S1_STORAGE_MAX = 32767.0
# Upstream pads each pixel's valid observations up to the next multiple of 8, at most 256.
SEQUENCE_BIN = 8
MAX_SEQUENCE = 256
# suffix, immutable HF revision, latent width, depth, FFN width
STUDENTS = {
    "nano": ("N", "bd08c90bf56ca6a1e7609a395cd47115fa12f1d8", 36, 2, 384),
    "small": ("S", "9e1a725f1ac1a3a8ab93fd85b08633754cacb508", 64, 4, 1024),
    "medium": ("M", "8c80b926f67cb0b44c2cd41d0226e61741503b9a", 110, 4, 1792),
    "large": ("L", "24e186649bdd544e7c770f277444f3f88c71571c", 160, 4, 2560),
}


@dataclass(frozen=True)
class S1Stream:
    """One Sentinel-1 orbit's VV and VH input channels and their upstream statistics."""

    indices: tuple[int, int]
    mean: tuple[float, float]
    std: tuple[float, float]


@dataclass(frozen=True)
class PixelSeries:
    """Per-pixel observation series of one modality, flattened over batch and space.

    Attributes:
        values: ``(N, L, C)`` normalized observations.
        valid: ``(N, L)`` bool, ``True`` for observations the student reads.
        doy: ``(N, L)`` day of year of each observation.
    """

    values: torch.Tensor
    valid: torch.Tensor
    doy: torch.Tensor

    @classmethod
    def from_maps(
        cls, values: torch.Tensor, valid: torch.Tensor, doy: torch.Tensor
    ) -> "PixelSeries":
        """Flatten ``(B, L, C, H, W)`` values, ``(B, L, H, W)`` validity and ``(B, L)`` dates."""
        batch, steps, channels, height, width = values.shape
        days = doy.to(values.device, values.dtype)[:, :, None, None].expand(
            batch, steps, height, width
        )
        return cls(
            values=values.permute(0, 3, 4, 1, 2).reshape(-1, steps, channels),
            valid=valid.permute(0, 2, 3, 1).reshape(-1, steps),
            doy=days.permute(0, 2, 3, 1).reshape(-1, steps),
        )

    def tokens(self, pixels: torch.Tensor, pattern: list[int]) -> torch.Tensor:
        """Return ``(G, len(pattern), C + 1)`` student inputs; an empty pattern gives a zero token.

        ``pattern`` indexes each pixel's valid observations in acquisition order.
        """
        if not pattern:
            return self.values.new_zeros((len(pixels), 1, self.values.shape[-1] + 1))
        order = torch.argsort((~self.valid[pixels]).to(torch.uint8), dim=1, stable=True)
        positions = order[:, torch.tensor(pattern, device=order.device)]
        values = self.values[pixels].gather(
            1, positions[:, :, None].expand(-1, -1, self.values.shape[-1])
        )
        days = self.doy[pixels].gather(1, positions)
        return torch.cat([values, days[:, :, None]], dim=-1)


def token_pattern(count: int) -> list[int]:
    """Return which of a pixel's ``count`` valid observations fill upstream's sequence bin.

    The bin is the next multiple of 8 at or above ``count``, at most 256. As upstream's
    ``_pad_pattern`` (``tessera_infer_v2/student/infer.py``) does, longer series are subsampled
    evenly; shorter ones are padded with the middle observation of each of ``bin - count``
    contiguous splits when that at most doubles them, and cyclically otherwise.
    """
    size = min(MAX_SEQUENCE, -(-count // SEQUENCE_BIN) * SEQUENCE_BIN)
    if count >= size:
        return np.linspace(0, count - 1, size, dtype=np.int64).tolist()
    remain = size - count
    if remain <= count:
        fill = [int(split[len(split) // 2]) for split in np.array_split(np.arange(count), remain)]
    else:
        fill = [k % count for k in range(remain)]
    return [*range(count), *fill]


def _midpoint(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    """Return the elementwise mean of two VV/VH pairs."""
    return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)


def _s1_streams(bands: list[BandSpec]) -> list[S1Stream]:
    """Group Sentinel-1 bands by orbit tag into VV/VH streams with their upstream statistics."""
    groups: dict[str, dict[str, int]] = defaultdict(dict)
    for index, band in enumerate(bands):
        if band.sensor in SAR_ORBIT_SENSORS:
            if band.unit != "db":
                raise BandCompatibilityError(
                    f"Tessera's S1 branch needs dB backscatter: {band.name}."
                )
            groups[band.sensor][sar_polarization(band)] = index
    streams = []
    for sensor, polarizations in groups.items():
        if set(polarizations) != {"vv", "vh"}:
            raise BandCompatibilityError(
                f"Tessera's S1 branch reads exactly VV and VH per orbit; {sensor!r} selects "
                f"{sorted(polarizations)}."
            )
        if sensor == "s1_asc":
            mean, std = S1_ASC_MEAN, S1_ASC_STD
        elif sensor == "s1_desc":
            mean, std = S1_DESC_MEAN, S1_DESC_STD
        else:
            # Orbit-agnostic tags average the two directions' statistics.
            mean = _midpoint(S1_ASC_MEAN, S1_DESC_MEAN)
            std = _midpoint(S1_ASC_STD, S1_DESC_STD)
        streams.append(S1Stream((polarizations["vv"], polarizations["vh"]), mean, std))
    if not streams:
        raise BandCompatibilityError("Tessera sentinel1=True needs Sentinel-1 VV and VH bands.")
    return streams


def load_student(variant: str, checkpoint_path: str | Path | None = None) -> PixelStudent:
    """Verify an official checkpoint and load its encoder strictly on CPU."""
    if variant not in STUDENTS:
        raise ValueError(f"Unknown Tessera V2 student {variant!r}; choose {tuple(STUDENTS)}.")
    suffix, revision, latent, layers, ffn = STUDENTS[variant]
    filename = f"student_{variant}.pt"
    path = fetch_pinned_file(
        f"geotessera/TESSERA-V-2.0-2B-{suffix}",
        f"ckpt/{filename}",
        revision,
        load_checksums("tessera_v2.sha256")[filename],
        local_path=checkpoint_path,
    )
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or set(payload) != {"args", "model"}:
        raise ValueError("Tessera student checkpoint must contain exactly 'args' and 'model'.")
    expected = {
        "repr_dim": 128,
        "latent_dim": latent,
        "num_layers": layers,
        "nhead": 4,
        "dim_feedforward": ffn,
        "max_seq_len": 256,
        "matryoshka_dims": "16,32,64,128",
        "student_type": "transformer",
        "enable_qk_norm": False,
    }
    if payload["args"] != expected:
        raise ValueError(f"Tessera {variant} architecture metadata mismatch: {payload['args']!r}")
    model = PixelStudent(
        latent_dim=payload["args"]["latent_dim"],
        num_layers=payload["args"]["num_layers"],
        nhead=payload["args"]["nhead"],
        dim_feedforward=payload["args"]["dim_feedforward"],
    )
    model.load_state_dict(payload["model"], strict=True)
    return model.eval()


class TesseraBenchModel(BenchModel):
    """Extract final Tessera V2 student features from Sentinel-2 snapshots or pixel time series.

    Inputs are BCHW raw L2A DN or reflectance. Missing S2 channels are filled with
    their pretraining means. Dates are aligned sample DOYs, or ``fallback_doy``.
    Snapshots give the S1 branch the upstream missing-modality token, not imagery.

    :meth:`encode_series` reads each pixel's whole series as the released students do: every valid
    observation with its own day of year, padded to upstream's sequence bin, gives one embedding
    per pixel. With ``sentinel1=True`` the selected VV/VH bands feed the S1 branch there.

    Args:
        bands: Ordered :class:`BandSpec` list of Sentinel-2 input channels, plus Sentinel-1 VV and
            VH (dB) channels per orbit when ``sentinel1`` is set.
        variant: Released student size (``"nano"``, ``"small"``, ``"medium"``, or ``"large"``).
        embedding_dim: Output embedding dimension (``16``, ``32``, ``64``, or ``128``).
        batch_pixels: Maximum pixel observations (pixels times sequence length) per student
            batch; a snapshot has one observation per pixel.
        fallback_doy: Day of year (1..366) used when sample dates are unavailable.
        normalization: Normalization mode (must be ``"model_native"``).
        checkpoint_path: Optional local checkpoint file overriding the Hub download.
        protocol: Snapshot preprocessing protocol identifier (``"s2-snapshot-v1"``).
        weights_revision: Optional Hub revision verified against the pinned student revision.
        source_revision: Upstream Tessera source revision identifier.
        image_size: Must be ``None``; Tessera runs on native spatial grids.
        sentinel1: Accept Sentinel-1 VV/VH bands for series encoding. Snapshots stay S2-only.
    """

    supports_series: ClassVar[bool] = True
    #: Series encoding gives one embedding per pixel for the whole series.
    fuses_time: ClassVar[bool] = True
    handles_own_normalization = True
    feature_layout = "nchw"
    probe_input_size = 8
    snapshot_only = True
    wants_resolved_image_size = True
    _s2_mean: torch.Tensor
    _s2_std: torch.Tensor

    def __init__(  # noqa: PLR0913 - explicit model preset options
        self,
        bands: list[BandSpec],
        *,
        variant: Literal["nano", "small", "medium", "large"] = "medium",
        embedding_dim: Literal[16, 32, 64, 128] = 128,
        batch_pixels: int = 32768,
        fallback_doy: int = 183,
        normalization: str = "model_native",
        checkpoint_path: str | Path | None = None,
        protocol: str = "s2-snapshot-v1",
        weights_revision: str | None = None,
        source_revision: str = SOURCE_REVISION,
        image_size: int | None = None,
        sentinel1: bool = False,
    ) -> None:
        if image_size is not None:
            raise ValueError(
                "Tessera's snapshot protocol requires native grids: set input.image_size to null."
            )
        if normalization != "model_native":
            raise UnsupportedNormalizationError("Tessera V2 requires --normalization model.")
        if variant not in STUDENTS or embedding_dim not in (16, 32, 64, 128):
            raise ValueError("Choose a released Tessera student and embedding_dim 16/32/64/128.")
        if (
            type(batch_pixels) is not int
            or batch_pixels <= 0
            or type(fallback_doy) is not int
            or not 1 <= fallback_doy <= 366
        ):
            raise ValueError("batch_pixels must be positive and fallback_doy must be 1..366.")
        if protocol != "s2-snapshot-v1" or source_revision != SOURCE_REVISION:
            raise ValueError("Unsupported Tessera preprocessing/source revision.")
        if weights_revision is not None and weights_revision != STUDENTS[variant][1]:
            raise ValueError("weights_revision must match the pinned official student.")
        super().__init__(bands, normalization=normalization)
        self._s2_indices = [i for i, b in enumerate(bands) if b.sensor == "s2"]
        self._s2_bands = [bands[i] for i in self._s2_indices]
        if not self._s2_bands:
            raise BandCompatibilityError("Tessera snapshot evaluation requires Sentinel-2 bands.")
        self._s1_streams = _s1_streams(bands) if sentinel1 else []
        if len(self._s2_indices) + 2 * len(self._s1_streams) != len(bands):
            raise BandCompatibilityError(
                "Tessera requires an explicit S2-only band selection, plus Sentinel-1 VV/VH with "
                "sentinel1=True; other bands are unsupported."
            )
        self._source_unit = detect_input_unit(self._s2_bands)
        if self._source_unit == InputUnit.UINT8:
            raise BandCompatibilityError(
                "Tessera requires calibrated S2 DN/reflectance, not unverified uint8 imagery."
            )
        self.register_buffer("_s2_mean", torch.tensor(S2_MEAN).view(1, 10, 1, 1))
        self.register_buffer("_s2_std", torch.tensor(S2_STD).view(1, 10, 1, 1))
        self.embedding_dim = embedding_dim
        self.batch_pixels = batch_pixels
        self.fallback_doy = fallback_doy
        self.backbone = load_student(variant, checkpoint_path)
        self.spatial_features = nn.Identity()
        self.pyramid = nn.ModuleDict(
            {f"s{stride}": nn.AvgPool2d(stride, ceil_mode=True) for stride in PYRAMID_STRIDES}
        )
        self._reported_missing = False

    @property
    def embed_dim(self) -> int:
        """Channels of each output map: the Matryoshka prefix ``embedding_dim``."""
        return self.embedding_dim

    @override
    def normalize_inputs(self, images: torch.Tensor) -> torch.Tensor:
        """Map physical S2 bands and standardize exactly once."""
        if images.ndim != 4 or images.shape[1] != self.num_channels:
            raise ValueError("Tessera snapshot inputs must be BCHW with the declared bands.")
        if self._s1_streams:
            raise ValueError("Tessera snapshots read S2 only; sentinel1 applies to encode_series.")
        if not torch.isfinite(images).all():
            raise ValueError("Tessera input contains non-finite observations.")
        return self._normalize_s2(images[:, self._s2_indices])

    def _normalize_s2(self, s2: torch.Tensor) -> torch.Tensor:
        """Standardize finite ``(N, C_s2, H, W)`` S2 channels into Tessera's band order."""
        selected = to_s2_dn(s2.float(), self._source_unit)
        mapped, missing = map_to_model_bands(
            selected,
            self._s2_bands,
            list(S2_BANDS),
            policy=BandMappingPolicy(allow_missing=True, band_fallbacks={}),
        )
        if all(missing):
            raise BandCompatibilityError("No selected S2 band maps to a Tessera input channel.")
        normalized = (mapped - self._s2_mean.float()) / (self._s2_std.float() + 1e-9)
        normalized[:, missing] = 0
        if any(missing) and not self._reported_missing:
            logger.warning(
                "Tessera mean-filled S2 bands: %s",
                [band for band, absent in zip(S2_BANDS, missing, strict=True) if absent],
            )
            self._reported_missing = True
        return normalized

    def _dates(self, images: torch.Tensor, doy: torch.Tensor | None) -> torch.Tensor:
        batch = images.shape[0]
        dates = (
            torch.full((batch,), self.fallback_doy, device=images.device)
            if doy is None
            else doy.to(images.device).reshape(-1)
        )
        if dates.numel() == 1:
            dates = dates.expand(batch)
        if dates.numel() != batch or not torch.isfinite(dates).all():
            raise ValueError("Tessera requires one finite ordinal DOY per snapshot.")
        if ((dates < 1) | (dates > 366) | (dates != dates.long())).any():
            raise ValueError("Tessera snapshot DOY must be an integer in 1..366.")
        return dates

    def _encode_snapshot(self, s2: torch.Tensor) -> torch.Tensor:
        """Encode one observation per pixel as the released eight-copy bucket would.

        Eight identical tokens with one date attend uniformly to each other and pool to that
        token, so a single token gives the same output. The missing-S1 token is the same for
        every pixel, so the S1 branch runs once and is broadcast.
        """
        student = self.backbone
        s1 = student.s1_backbone(s2.new_zeros((1, 1, 3))).expand(len(s2), -1)
        return student.dim_reducer(torch.cat([student.s2_backbone(s2), s1], dim=-1))

    def _dense_features(
        self, images: torch.Tensor, doy: torch.Tensor | None = None
    ) -> torch.Tensor:
        batch, _, height, width = images.shape
        dates = self._dates(images, doy).repeat_interleave(height * width)
        pixels = images.permute(0, 2, 3, 1).reshape(-1, 10)

        def snapshots(start: int, stop: int) -> tuple[torch.Tensor]:
            return (torch.cat([pixels[start:stop], dates[start:stop, None]], dim=1)[:, None, :],)

        dense = run_in_chunks(
            self._encode_snapshot,
            snapshots,
            len(pixels),
            self.batch_pixels,
            checkpointed=parameters_train(self.backbone.parameters()),
            merge=lambda chunks: torch.cat([chunk[:, : self.embedding_dim] for chunk in chunks]),
        ).reshape(batch, height, width, self.embedding_dim)
        features = self.spatial_features(dense.permute(0, 3, 1, 2).contiguous())
        # Pooled levels exist only for forward hooks (UPerNet's pyramid); they are not returned.
        for level in self.pyramid.values():
            level(features)
        return features

    @override
    def _forward_patch_features(self, images: torch.Tensor) -> torch.Tensor:
        return self._dense_features(images).mean(dim=(-2, -1))

    @override
    def forward_batch(
        self, images: torch.Tensor, *, doy: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Use an aligned sample date, falling back only when metadata is absent."""
        return self._dense_features(self.normalize_inputs(images), doy).mean(dim=(-2, -1))

    def encode_series(
        self,
        frames: torch.Tensor,
        *,
        doy: torch.Tensor,
        year: torch.Tensor,
        frame_valid: torch.Tensor,
        pixel_valid: torch.Tensor | None,
    ) -> torch.Tensor:
        """Encode each pixel's whole series into one embedding.

        An S2 observation is read when its frame is valid, ``pixel_valid`` (the optical cloud
        mask) allows it, and its raw bands are not all zero. An S1 observation is read when its
        frame is valid and its VV/VH pair is neither all zero nor at or below -25 dB, the pair
        upstream's int16 storage records as missing. Each pixel's valid observations keep their
        acquisition order and day of year and are padded to upstream's sequence bin (see
        :func:`token_pattern`); ``year`` is unused because the student encodes day of year only.
        Pixels without any valid observation get zero embeddings. At most ``batch_pixels``
        pixel observations (pixels times padded sequence length) run per student batch.

        Args:
            frames: ``(B, T, C, H, W)`` raw inputs in the declared band order.
            doy: ``(B, T)`` day of year (1..366) of each frame.
            year: ``(B, T)`` calendar year of each frame.
            frame_valid: ``(B, T)`` bool, ``False`` for padded or invalid frames.
            pixel_valid: Optional ``(B, T, H, W)`` bool S2 pixel validity.

        Returns:
            ``(B, 1, embed_dim, H, W)`` embeddings: time is fused, so ``T_out`` is 1.
        """
        del year
        if frames.ndim != 5 or frames.shape[2] != self.num_channels:
            raise ValueError(
                "Tessera series inputs must be (B, T, C, H, W) with the declared bands."
            )
        batch, steps, _, height, width = frames.shape
        if doy.shape != (batch, steps) or frame_valid.shape != (batch, steps):
            raise ValueError("doy and frame_valid must be (B, T).")
        if pixel_valid is not None and pixel_valid.shape != (batch, steps, height, width):
            raise ValueError("pixel_valid must be (B, T, H, W).")
        frame_valid = frame_valid.to(frames.device, torch.bool)
        days = doy.to(frames.device)
        if ((days < 1) | (days > 366))[frame_valid].any():
            raise ValueError("Valid Tessera frames need a day of year in 1..366.")
        valid = frame_valid[:, :, None, None].expand(batch, steps, height, width)
        s2_valid = valid if pixel_valid is None else valid & pixel_valid.to(valid.device)
        s2_raw = torch.where(s2_valid[:, :, None], frames[:, :, self._s2_indices].float(), 0.0)
        if not torch.isfinite(s2_raw).all():
            raise ValueError("Tessera series contains non-finite valid observations.")
        s2_valid = s2_valid & (s2_raw != 0).any(dim=2)
        s2 = self._normalize_s2(s2_raw.flatten(0, 1)).unflatten(0, (batch, steps))
        s1 = None
        if self._s1_streams:
            parts = [self._s1_series(frames, valid, stream) for stream in self._s1_streams]
            s1 = PixelSeries.from_maps(
                torch.cat([values for values, _ in parts], dim=1),
                torch.cat([ok for _, ok in parts], dim=1),
                days.repeat(1, len(parts)),
            )
        pixels = self._encode_pixel_series(PixelSeries.from_maps(s2, s2_valid, days), s1)
        return pixels.reshape(batch, height, width, -1).permute(0, 3, 1, 2)[:, None].contiguous()

    @staticmethod
    def _s1_series(
        frames: torch.Tensor, valid: torch.Tensor, stream: S1Stream
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return one orbit's standardized ``(B, T, 2, H, W)`` VV/VH and observation validity."""
        db = torch.where(valid[:, :, None], frames[:, :, list(stream.indices)].float(), 0.0)
        if not torch.isfinite(db).all():
            raise ValueError("Tessera series contains non-finite valid S1 observations.")
        stored = ((2.0 * db + 50.0) * 200.0).clamp(0.0, S1_STORAGE_MAX)
        observed = valid & (db != 0).any(dim=2) & (stored > 0).any(dim=2)
        mean = torch.tensor(stream.mean, device=db.device).view(1, 1, 2, 1, 1)
        std = torch.tensor(stream.std, device=db.device).view(1, 1, 2, 1, 1)
        return (stored - mean) / (std + 1e-9), observed

    def _encode_pixel_series(self, s2: PixelSeries, s1: PixelSeries | None) -> torch.Tensor:
        """Run the student on pixels grouped by their S2 and S1 observation counts."""
        s2_counts = s2.valid.sum(dim=1)
        s1_counts = s1.valid.sum(dim=1) if s1 is not None else torch.zeros_like(s2_counts)
        keys, groups = torch.unique(
            torch.stack([s2_counts, s1_counts], dim=1), dim=0, return_inverse=True
        )
        out = s2.values.new_zeros((len(s2_counts), self.embedding_dim))
        for group, (s2_count, s1_count) in enumerate(keys.tolist()):
            if not (s2_count or s1_count):
                continue
            members = torch.nonzero(groups == group)[:, 0]
            s2_pattern = token_pattern(s2_count) if s2_count else []
            s1_pattern = token_pattern(s1_count) if s1_count else []
            chunk = max(1, self.batch_pixels // max(len(s2_pattern), len(s1_pattern), 1))
            for start in range(0, len(members), chunk):
                pixels = members[start : start + chunk]
                s1_tokens = (
                    s1.tokens(pixels, s1_pattern)
                    if s1 is not None
                    else s2.values.new_zeros((len(pixels), 1, 3))
                )
                encoded = self.backbone.encode(s2.tokens(pixels, s2_pattern), s1_tokens)
                out[pixels] = encoded[:, : self.embedding_dim].float()
        return out
