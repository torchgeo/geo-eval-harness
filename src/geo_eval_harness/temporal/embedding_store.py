"""Encode time-series splits once, store the embeddings on disk, and serve them to head training.

A store is one directory per :class:`StoreKey` under the configured root::

    <root>/<sha256 of the key>/
        manifest.json          key fields, storage dtype, time axis, per-split shapes, mask dtype,
                               commit, time
        <split>/features.npy   (N, T_out, D, h, w) embeddings in the storage dtype
        <split>/doy.npy        (N, T) long day of year of each input frame; 0 for padding
        <split>/frame_valid.npy  (N, T) bool input frame validity
        <split>/mask.npy       (N, H, W) int64 label maps, or float32 regression targets with NaN
                               for no data
        <split>/sample_ids.npy (N,) long positions of the samples in the encoded dataset

Each split is encoded into ``<split>.partial`` and renamed when complete, then listed in the
manifest. A listed split is reused and never recomputed; anything else in the directory is a
leftover of an interrupted run and is discarded. A file lock serializes writers of one key.
"""

import dataclasses
import hashlib
import json
import logging
import math
import os
import shutil
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol, overload, override

import numpy as np
import torch
from filelock import FileLock
from torch import nn
from torch.utils.data import DataLoader, Dataset

from geo_eval_harness.segmentation_probe import SegmentationProbe
from geo_eval_harness.temporal.encoding import SeriesEncoder
from geo_eval_harness.temporal.head_training import EmbeddingSample, PreloadedSplit
from geo_eval_harness.temporal.series import TemporalBatch, TemporalSeries, collate_series

logger = logging.getLogger(__name__)

#: Version of the on-disk layout; part of every key digest.
STORE_FORMAT = 3

_MANIFEST = "manifest.json"
_STORAGE_DTYPES = {"float16": np.float16, "float32": np.float32}
_ARRAYS = ("features", "doy", "frame_valid", "mask")
#: Stored dtype of label maps and of regression targets.
_MASK_DTYPES = {False: np.int64, True: np.float32}
#: Samples copied to the device at a time by :func:`preload_split`, which bounds host memory.
_PRELOAD_CHUNK = 256

type TimeAxis = Literal["per_frame", "fused"]


@dataclass(frozen=True, kw_only=True)
class StoreKey:
    """Everything that determines the stored embeddings of one dataset.

    Attributes:
        model: Model name.
        target: Import path of a custom model, or ``None`` for a registered one.
        kwargs: Model constructor kwargs; must be JSON-serializable.
        normalization: Effective input normalization of the model.
        bands: Canonical input band names, in order.
        image_size: Input resize side, or ``None`` when images keep their size.
        interpolation: Resize interpolation of the frames (``InputConfig.interpolation``).
        partition: Training partition of the dataset.
        dataset: Dataset name.
        input_config: Temporal input configuration (``TemporalConfig.input_config``).
        steps: Steps of the ``even`` input configuration, else ``None``.
        cloud_mask: Whether cloudy pixels are masked before compositing.
        encoder_mode: ``"per_frame"`` or ``"native"``.
        cache_dtype: Storage dtype, ``"float16"`` or ``"float32"``.
        layer: The hooked backbone layer of per-frame encoding; ``None`` for native encoders.
    """

    model: str
    target: str | None
    kwargs: Mapping[str, Any]
    normalization: str
    bands: tuple[str, ...]
    image_size: int | None
    interpolation: str
    partition: str
    dataset: str
    input_config: str
    steps: int | None
    cloud_mask: bool
    encoder_mode: Literal["per_frame", "native"]
    cache_dtype: Literal["float16", "float32"]
    layer: str | None

    def __post_init__(self) -> None:
        """Reject a layer that disagrees with the encoder mode and unknown storage dtypes."""
        if (self.encoder_mode == "per_frame") != (self.layer is not None):
            raise ValueError("layer is required for per_frame encoding and only there")
        if self.cache_dtype not in _STORAGE_DTYPES:
            raise ValueError(f"cache_dtype must be one of {sorted(_STORAGE_DTYPES)}")

    def fields(self) -> dict[str, Any]:
        """Return the key fields as JSON values."""
        return json.loads(json.dumps(dataclasses.asdict(self), sort_keys=True))

    def digest(self) -> str:
        """Return the hex sha256 that names this key's store directory."""
        payload = json.dumps(
            {"format": STORE_FORMAT, **self.fields()}, sort_keys=True, separators=(",", ":")
        )
        return hashlib.sha256(payload.encode()).hexdigest()


class BatchEncoder(Protocol):
    """Map a collated series batch to ``(B, T_out, D, h, w)`` float32 embeddings on the CPU.

    ``T_out`` is the batch's ``T`` (one map per input frame, zeros on invalid frames) for a
    ``per_frame`` time axis and 1 for a ``fused`` one.
    """

    @property
    def mode(self) -> Literal["per_frame", "native"]:
        """Return the encoder mode of the store key."""
        ...

    @property
    def time_axis(self) -> TimeAxis:
        """Return whether outputs keep one map per frame or fuse time."""
        ...

    @property
    def layer(self) -> str | None:
        """Return the hooked layer of the store key."""
        ...

    def __call__(self, batch: TemporalBatch) -> torch.Tensor:
        """Encode one batch."""
        ...


class PerFrameEncoder:
    """Encode every valid frame of a series as an image with a frozen single-image backbone.

    The time axis is folded into the batch and only valid frames reach the backbone, each with
    its own day of year. Features come from the probe's hook on ``layer`` after the probe's
    feature processing (token grids, layouts), and the model applies its own normalization, as
    in segmentation probing. The backbone runs in eval mode in float32 without autocast. The
    probe is built on the first call, so a reused store never touches the backbone.

    Args:
        model: The backbone, usually a ``BenchModel``; frozen when the probe is built.
        layer: Hooked layer, the deepest (first) of the model's ``segmentation.layers``.
        device: Device of ``model``; inputs are moved there.
        frame_batch_size: Most frames per backbone call; ``None`` encodes a batch at once.
    """

    mode: Literal["per_frame"] = "per_frame"
    time_axis: TimeAxis = "per_frame"

    def __init__(
        self,
        model: nn.Module,
        layer: str,
        *,
        device: torch.device,
        frame_batch_size: int | None = None,
    ) -> None:
        if frame_batch_size is not None and frame_batch_size < 1:
            raise ValueError("frame_batch_size must be positive")
        self.model = model
        self.layer = layer
        self.device = device
        self.frame_batch_size = frame_batch_size
        self._probe: SegmentationProbe | None = None
        self._map_shape: tuple[int, int, int] | None = None

    def _get_probe(self) -> SegmentationProbe:
        if self._probe is None:
            # The probe's head is unused; only its hooks and feature processing are.
            self._probe = SegmentationProbe(self.model, [self.layer], num_classes=1, amp=False)
        return self._probe

    def _encode_frames(self, images: torch.Tensor, doy: torch.Tensor) -> torch.Tensor:
        """Return ``(N, D, h, w)`` float32 CPU maps of ``(N, C, H, W)`` frames."""
        probe = self._get_probe()
        step = self.frame_batch_size or len(images)
        maps = []
        for start in range(0, len(images), step):
            chunk = slice(start, start + step)
            (feature,) = probe.backbone_features(
                images[chunk].to(self.device, torch.float32), doy[chunk].to(self.device)
            )
            maps.append(feature.float().cpu())
        return torch.cat(maps)

    @torch.no_grad()
    def __call__(self, batch: TemporalBatch) -> torch.Tensor:
        """Return ``(B, T, D, h, w)`` maps with zeros on invalid frames."""
        batch_size, steps = batch.frame_valid.shape
        valid = batch.frame_valid.flatten()
        images, doy = batch.frames.flatten(0, 1), batch.doy.flatten()
        if bool(valid.any()):
            maps = self._encode_frames(images[valid], doy[valid])
            self._map_shape = (maps.shape[1], maps.shape[2], maps.shape[3])
        else:
            if self._map_shape is None:
                # A batch without valid frames gives no map size; one empty frame reveals it.
                shape = self._encode_frames(images[:1], doy[:1]).shape
                self._map_shape = (shape[1], shape[2], shape[3])
            maps = torch.empty((0, *self._map_shape))
        out = maps.new_zeros((batch_size * steps, *maps.shape[1:]))
        out[valid] = maps
        return out.view(batch_size, steps, *maps.shape[1:])


class NativeEncoder:
    """Adapt a :class:`~geo_eval_harness.temporal.encoding.SeriesEncoder` to the store.

    Args:
        encoder: The series encoder; it is put in eval mode if it is a module.
        device: Device the encoder runs on; inputs are moved there as float32.
    """

    mode: Literal["native"] = "native"
    layer: str | None = None

    def __init__(self, encoder: SeriesEncoder, *, device: torch.device) -> None:
        if not isinstance(encoder, SeriesEncoder):
            raise TypeError(f"{type(encoder).__name__} does not implement SeriesEncoder")
        if not isinstance(encoder.fuses_time, bool):
            raise TypeError("SeriesEncoder.fuses_time must be a bool")
        self.encoder = encoder
        self.device = device
        self.time_axis: TimeAxis = "fused" if encoder.fuses_time else "per_frame"

    @torch.no_grad()
    def __call__(self, batch: TemporalBatch) -> torch.Tensor:
        """Return ``(B, T_out, D, h, w)`` embeddings, per-frame ones zeroed on invalid frames."""
        if isinstance(self.encoder, nn.Module):
            self.encoder.eval()
        pixel_valid = batch.pixel_valid
        out = self.encoder.encode_series(
            batch.frames.to(self.device, torch.float32),
            doy=batch.doy.to(self.device),
            year=batch.year.to(self.device),
            frame_valid=batch.frame_valid.to(self.device),
            pixel_valid=None if pixel_valid is None else pixel_valid.to(self.device),
        )
        batch_size, steps = batch.frame_valid.shape
        fused = self.time_axis == "fused"
        expected = 1 if fused else steps
        if out.ndim != 5 or out.shape[0] != batch_size or out.shape[1] != expected:
            raise ValueError(
                f"encode_series with fuses_time={fused} must return (B, T_out, D, h, w) with "
                f"B={batch_size} and T_out={expected}, got {tuple(out.shape)}"
            )
        if out.shape[2] != self.encoder.embed_dim:
            raise ValueError(f"expected {self.encoder.embed_dim} channels, got {out.shape[2]}")
        out = out.float().cpu()
        if not fused:
            out = out * batch.frame_valid[:, :, None, None, None]
        return out


def store_dir(root: str | Path, key: StoreKey) -> Path:
    """Return the store directory of ``key`` under ``root``."""
    return Path(root).expanduser() / key.digest()


def _git_commit() -> str | None:
    """Return the harness checkout's commit, or ``None`` outside a git checkout."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):  # allow-except: no git checkout or binary
        return None
    return result.stdout.strip() or None


def _read_manifest(directory: Path) -> dict[str, Any] | None:
    path = directory / _MANIFEST
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _write_manifest(directory: Path, manifest: dict[str, Any]) -> None:
    staged = directory / f"{_MANIFEST}.partial"
    staged.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(staged, directory / _MANIFEST)


def _discard_leftovers(directory: Path, splits: Iterable[str]) -> None:
    """Remove every entry that is neither the manifest nor a complete split."""
    keep = {_MANIFEST, *splits}
    for entry in directory.iterdir():
        if entry.name in keep:
            continue
        logger.info("Discarding incomplete embedding store entry %s", entry)
        if entry.is_dir():
            shutil.rmtree(entry)
        else:
            entry.unlink()


def _pad_time(chunk: np.ndarray, steps: int) -> np.ndarray:
    """End-pad axis 1 of ``chunk`` with zeros up to ``steps``."""
    missing = steps - chunk.shape[1]
    if not missing:
        return chunk
    pad = [(0, 0)] * chunk.ndim
    pad[1] = (0, missing)
    return np.pad(chunk, pad)


def _encode_split(  # noqa: PLR0913 -- private worker of ensure_store with the same inputs
    target: Path,
    dataset: Dataset[TemporalSeries],
    encoder: BatchEncoder,
    *,
    storage_dtype: type[np.floating],
    batch_size: int,
    num_workers: int,
) -> dict[str, list[int]]:
    """Encode ``dataset`` into ``target`` and return the array shapes.

    Masks keep the dataset's kind: int64 label maps or float32 regression targets.

    Batches are written as chunk files first because ``T`` may differ between batches; the
    chunks are then copied into one end-padded memory-mapped array per field.
    """
    chunks = target / "chunks"
    chunks.mkdir(parents=True)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_series,
    )
    count = 0
    for index, batch in enumerate(loader):
        features = encoder(batch)
        arrays = {
            "features": features.numpy().astype(storage_dtype),
            "doy": batch.doy.numpy().astype(np.int64),
            "frame_valid": batch.frame_valid.numpy(),
            "mask": batch.mask.numpy().astype(_MASK_DTYPES[batch.mask.is_floating_point()]),
        }
        if (
            index
            and arrays["mask"].dtype != np.load(chunks / "000000_mask.npy", mmap_mode="r").dtype
        ):
            raise ValueError("A split mixes label maps and regression targets.")
        for name, array in arrays.items():
            np.save(chunks / f"{index:06d}_{name}.npy", array)
        count += len(batch.mask)
    if count == 0:
        raise ValueError("Cannot store an empty split.")
    shapes = {name: _assemble(chunks, name) for name in _ARRAYS}
    shutil.rmtree(chunks)
    np.save(target / "sample_ids.npy", np.arange(count, dtype=np.int64))
    shapes["sample_ids"] = [count]
    return shapes


def _assemble(chunks: Path, name: str) -> list[int]:
    """Copy the chunks of one field into ``<name>.npy`` and return its shape."""
    paths = sorted(chunks.glob(f"*_{name}.npy"))
    parts = [np.load(path, mmap_mode="r") for path in paths]
    first = parts[0]
    shape = [sum(len(part) for part in parts), *first.shape[1:]]
    if name != "mask":
        shape[1] = max(part.shape[1] for part in parts)
    del parts
    out = np.lib.format.open_memmap(
        chunks.parent / f"{name}.npy", mode="w+", dtype=first.dtype, shape=tuple(shape)
    )
    start = 0
    for path in paths:
        chunk = np.load(path)
        if name != "mask":
            chunk = _pad_time(chunk, shape[1])
        out[start : start + len(chunk)] = chunk
        start += len(chunk)
    out.flush()
    del out
    return shape


def ensure_store(  # noqa: PLR0913 -- location, key, data, encoder, and loader settings are independent
    root: str | Path,
    key: StoreKey,
    splits: Mapping[str, Dataset[TemporalSeries]],
    encoder: BatchEncoder,
    *,
    batch_size: int,
    num_workers: int = 0,
) -> Path:
    """Encode the splits that ``key``'s store lacks and return the store directory.

    Args:
        root: Root of all stores (``TemporalConfig.embedding_dir``).
        key: Identity of the stored embeddings.
        splits: Split name to a dataset of composited
            :class:`~geo_eval_harness.temporal.series.TemporalSeries`.
        encoder: Called only for splits that are not stored yet; its mode and layer must match
            ``key``.
        batch_size: Series per encoder call.
        num_workers: Data loader workers.

    Returns:
        The store directory, holding every requested split.

    Raises:
        ValueError: If the encoder disagrees with ``key``, a stored manifest belongs to another
            key or another time axis, or a split is empty.
    """
    if (encoder.mode, encoder.layer) != (key.encoder_mode, key.layer):
        raise ValueError(
            f"encoder ({encoder.mode}, layer {encoder.layer!r}) does not match the store key "
            f"({key.encoder_mode}, layer {key.layer!r})"
        )
    directory = store_dir(root, key)
    directory.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(f"{directory}.lock"):
        directory.mkdir(exist_ok=True)
        manifest = _read_manifest(directory) or {
            "format": STORE_FORMAT,
            "key": key.fields(),
            "digest": key.digest(),
            "storage_dtype": key.cache_dtype,
            "time_axis": encoder.time_axis,
            "splits": {},
        }
        if manifest["key"] != key.fields():
            raise ValueError(f"{directory} holds embeddings of another key")
        if manifest["time_axis"] != encoder.time_axis:
            raise ValueError(
                f"{directory} holds {manifest['time_axis']} embeddings; the encoder is "
                f"{encoder.time_axis}"
            )
        _discard_leftovers(directory, list(manifest["splits"]))
        for split, dataset in splits.items():
            if split in manifest["splits"]:
                logger.info("Reusing stored %s embeddings in %s", split, directory)
                continue
            logger.info("Encoding the %s split into %s", split, directory)
            staged = directory / f"{split}.partial"
            shapes = _encode_split(
                staged,
                dataset,
                encoder,
                storage_dtype=_STORAGE_DTYPES[key.cache_dtype],
                batch_size=batch_size,
                num_workers=num_workers,
            )
            mask_dtype = np.load(staged / "mask.npy", mmap_mode="r").dtype.name
            stored = {entry["mask_dtype"] for entry in manifest["splits"].values()}
            if stored - {mask_dtype}:
                raise ValueError(
                    f"{directory} holds {stored.pop()} masks; the {split} split has {mask_dtype}"
                )
            os.replace(staged, directory / split)
            manifest["splits"][split] = {
                "samples": shapes["sample_ids"][0],
                "shapes": shapes,
                "mask_dtype": mask_dtype,
                "git_commit": _git_commit(),
                "created": datetime.now(UTC).isoformat(),
            }
            _write_manifest(directory, manifest)
    return directory


class StoredSplit(Sequence[EmbeddingSample]):
    """Samples of one stored split, read lazily from memory-mapped arrays.

    Args:
        arrays: The split's memory-mapped arrays by field name.
        fused: Serve ``(D, h, w)`` aggregated features without dates instead of per-frame ones.
        indices: Positions of the served samples within the split.
    """

    def __init__(
        self, arrays: Mapping[str, np.ndarray], *, fused: bool, indices: np.ndarray
    ) -> None:
        self.arrays = arrays
        self.fused = fused
        self.indices = indices

    @property
    def sample_ids(self) -> np.ndarray:
        """Return the dataset positions of the served samples."""
        return np.asarray(self.arrays["sample_ids"][self.indices])

    @property
    def nbytes(self) -> int:
        """Return the bytes the served samples' features, dates, validity, and masks occupy."""
        names = ("features", "mask") if self.fused else _ARRAYS
        return sum(
            len(self.indices) * self.arrays[name].itemsize * math.prod(self.arrays[name].shape[1:])
            for name in names
        )

    @override
    def __len__(self) -> int:
        return len(self.indices)

    @overload
    def __getitem__(self, index: int) -> EmbeddingSample: ...

    @overload
    def __getitem__(self, index: slice) -> "StoredSplit": ...

    @override
    def __getitem__(self, index: int | slice) -> "EmbeddingSample | StoredSplit":
        if isinstance(index, slice):
            return StoredSplit(self.arrays, fused=self.fused, indices=self.indices[index])
        row = int(self.indices[index])

        def read(name: str) -> torch.Tensor:
            return torch.from_numpy(np.array(self.arrays[name][row]))

        if self.fused:
            return EmbeddingSample(read("features")[0], None, None, read("mask"))
        return EmbeddingSample(read("features"), read("doy"), read("frame_valid"), read("mask"))


def load_split(
    directory: str | Path, split: str, *, indices: Sequence[int] | np.ndarray | None = None
) -> StoredSplit:
    """Serve a stored split as :class:`EmbeddingSample` items backed by memory maps.

    Args:
        directory: A store directory returned by :func:`ensure_store`.
        split: Split name.
        indices: Positions to serve, such as a label-ratio subset; ``None`` serves all.

    Returns:
        A lazy sequence; each item reads one sample from disk.

    Raises:
        FileNotFoundError: If the store has no manifest or the split is not stored.
        IndexError: If an index is outside the split.
    """
    directory = Path(directory)
    manifest = _read_manifest(directory)
    if manifest is None:
        raise FileNotFoundError(f"No embedding store manifest in {directory}")
    if split not in manifest["splits"]:
        raise FileNotFoundError(f"Split {split!r} is not stored in {directory}")
    count = manifest["splits"][split]["samples"]
    if indices is None:
        rows = np.arange(count, dtype=np.int64)
    else:
        rows = np.asarray(indices, dtype=np.int64).reshape(-1)
        if rows.size and (rows.min() < 0 or rows.max() >= count):
            raise IndexError(f"indices must lie in [0, {count}) for split {split!r}")
    arrays = {
        name: np.load(directory / split / f"{name}.npy", mmap_mode="r")
        for name in (*_ARRAYS, "sample_ids")
    }
    return StoredSplit(arrays, fused=manifest["time_axis"] == "fused", indices=rows)


def _copy_rows(array: np.ndarray, rows: np.ndarray, device: torch.device) -> torch.Tensor:
    """Copy ``array[rows]`` to ``device`` in its dtype, :data:`_PRELOAD_CHUNK` rows at a time."""
    first = torch.from_numpy(np.asarray(array[rows[:1]]))
    out = torch.empty((len(rows), *first.shape[1:]), dtype=first.dtype, device=device)
    for start in range(0, len(rows), _PRELOAD_CHUNK):
        chunk = np.asarray(array[rows[start : start + _PRELOAD_CHUNK]])
        out[start : start + len(chunk)] = torch.from_numpy(chunk).to(device)
    return out


def preload_split(split: StoredSplit, device: torch.device) -> PreloadedSplit:
    """Copy the served samples of ``split`` to ``device`` for head training.

    Features keep the storage dtype; batches drawn from the result equal those collated from
    ``split`` sample by sample.
    """
    rows = split.indices
    features = _copy_rows(split.arrays["features"], rows, device)
    mask = _copy_rows(split.arrays["mask"], rows, device)
    if split.fused:
        return PreloadedSplit(features[:, 0], None, None, mask, None)
    lengths = torch.full((len(rows),), features.shape[1], dtype=torch.long)
    return PreloadedSplit(
        features,
        _copy_rows(split.arrays["doy"], rows, device),
        _copy_rows(split.arrays["frame_valid"], rows, device),
        mask,
        lengths,
    )
