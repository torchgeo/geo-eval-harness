"""Exact in-memory or memory-mapped copies of preprocessed segmentation samples.

Segmentation training reads every sample once per epoch, and some datasets decode compressed,
full-size, all-band files each time. A sample cache stores the transformed ``image`` and ``mask``
once (after band selection and resizing) and serves batches from it:

* ``disk``: ``.npy`` memory maps under a cache directory, built once and shared by concurrent runs
  through the OS page cache (one RAM copy however many jobs read it).
* ``host``: tensors in this process's RAM.
* ``gpu``: tensors on the training device; batches need no host-to-device copy.

Images stay float32 and masks are stored in an integer type that holds every label, so batches
are bitwise identical to the uncached loader, including the shuffled order. The cache is
therefore an execution setting and does not enter the config hash.
"""

import contextlib
import hashlib
import inspect
import json
import logging
import os
import shutil
import socket
import sys
import time
from collections.abc import Generator, Iterator, Sized
from pathlib import Path
from typing import Any, Literal, cast, override

import numpy as np
import torch
from torch.utils.data import BatchSampler, DataLoader, Dataset, RandomSampler, SequentialSampler

from . import loading

logger = logging.getLogger(__name__)

SampleCacheMode = Literal["none", "disk", "host", "gpu"]
_FORMAT_VERSION = 1
_LOCK_STALE_SECONDS = 6 * 3600
_SOURCE_ATTRS = (
    "dataset",
    "_inner",
    "_chained",
    "canonicalize",
    "decode_mask",
    "transform",
    "transforms",
)


def _mask_dtype(masks: torch.Tensor) -> np.dtype:
    if masks.is_floating_point():
        return np.dtype(np.float32)
    low, high = int(masks.min()), int(masks.max())
    if low >= 0 and high <= np.iinfo(np.uint8).max:
        return np.dtype(np.uint8)
    if np.iinfo(np.int16).min <= low and high <= np.iinfo(np.int16).max:
        return np.dtype(np.int16)
    return np.dtype(np.int64)


def _source_objects(dataset: Dataset[Any]) -> list[Any]:
    """Collect the classes and callables that produce or transform samples for ``dataset``."""
    objects: list[Any] = []
    seen_ids: set[int] = set()
    queue: list[object] = [dataset]
    while queue:
        obj = queue.pop()
        if obj is None or id(obj) in seen_ids:
            continue
        seen_ids.add(id(obj))
        if isinstance(obj, (list, tuple)):
            queue.extend(obj)
            continue
        if inspect.isroutine(obj) or isinstance(obj, type):
            objects.append(obj)
            owner = getattr(obj, "__self__", None)
            if owner is not None:
                objects.append(owner if isinstance(owner, type) else type(owner))
            continue
        objects.append(type(obj))
        queue.extend(
            child for attr in _SOURCE_ATTRS if (child := getattr(obj, attr, None)) is not None
        )
    return objects


def _source_digest(dataset: Dataset[Any]) -> str:
    """Hash the code that produces samples: dataset wrappers, transforms, and loading."""
    digest = hashlib.sha256()
    seen = set()
    for obj in [*_source_objects(dataset), loading]:
        module = inspect.getmodule(obj) or obj
        if module in seen:
            continue
        seen.add(module)
        try:
            digest.update(inspect.getsource(module).encode())
        except (OSError, TypeError):  # allow-except: source unavailable, hash the repr instead
            digest.update(repr(obj).encode())
    return digest.hexdigest()[:16]


@contextlib.contextmanager
def _worker_threads() -> Generator[None, None, None]:
    """Run Torch ops with one intra-op thread, as ``DataLoader`` workers do.

    CPU resizing can round differently with other thread counts, so samples produced in the main
    process would otherwise differ in the last bits from worker-produced ones.
    """
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(before)


def cache_key(dataset: Dataset[Any], identity: dict[str, object]) -> str:
    """Return a key for ``dataset`` from its run identity, code, length, and two sample digests.

    The sample digests catch changed data files under an unchanged configuration.
    """
    probe = hashlib.sha256()
    n = len(cast(Sized, dataset))
    with _worker_threads():
        for index in sorted({0, n - 1}) if n else []:
            sample = dataset[index]
            probe.update(sample["image"].numpy().tobytes())
            probe.update(sample["mask"].numpy().tobytes())
            if "doy" in sample:
                probe.update(sample["doy"].numpy().tobytes())
    payload = {
        "format": _FORMAT_VERSION,
        "identity": identity,
        "length": n,
        "source": _source_digest(dataset),
        "samples": probe.hexdigest()[:16],
    }
    encoded = json.dumps(payload, sort_keys=True, default=str).encode()
    return hashlib.sha256(encoded).hexdigest()[:20]


def _iterate(dataset: Dataset[Any], num_workers: int) -> Iterator[dict[str, torch.Tensor]]:
    # A private generator supplies the loader's base seed, so building leaves the global RNG alone.
    loader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=False,
        num_workers=num_workers,
        generator=torch.Generator(),
    )
    if num_workers:
        for batch in loader:
            yield batch
        return
    iterator = iter(loader)
    while True:
        with _worker_threads():
            batch = next(iterator, None)
        if batch is None:
            return
        yield batch


def _combine_doys(chunks: list[torch.Tensor], count: int) -> torch.Tensor | None:
    if not chunks:
        return None
    doys = torch.cat(chunks)
    if len(doys) != count:
        raise ValueError("Sample cache dates must be present for every sample or none.")
    return doys


def _materialize(
    dataset: Dataset[Any], num_workers: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    images, masks, dates = [], [], []
    for batch in _iterate(dataset, num_workers):
        image, mask = batch["image"], batch["mask"]
        if image.dtype != torch.float32:
            raise TypeError(f"Sample cache expects float32 images, got {image.dtype}.")
        images.append(image)
        masks.append(mask)
        if "doy" in batch:
            dates.append(batch["doy"])
    combined = torch.cat(images)
    return combined, torch.cat(masks), _combine_doys(dates, len(combined))


def _build_disk(dataset: Dataset[Any], directory: Path, num_workers: int) -> None:
    """Write ``images.npy``/``masks.npy`` into a temporary directory, then rename it into place."""
    tmp = directory.with_name(f"{directory.name}.tmp-{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    n = len(cast(Sized, dataset))
    images_mm = masks_mm = None
    offset = 0
    mask_chunks, date_chunks = [], []
    for batch in _iterate(dataset, num_workers):
        image, mask = batch["image"], batch["mask"]
        if image.dtype != torch.float32:
            raise TypeError(f"Sample cache expects float32 images, got {image.dtype}.")
        if images_mm is None:
            images_mm = np.lib.format.open_memmap(
                tmp / "images.npy", mode="w+", dtype=np.float32, shape=(n, *image.shape[1:])
            )
        images_mm[offset : offset + len(image)] = image.numpy()
        # Narrow copies leave /dev/shm and keep large splits' masks small in RAM; values are exact.
        mask_chunks.append(mask.numpy().astype(_mask_dtype(mask)))
        if "doy" in batch:
            date_chunks.append(batch["doy"].clone())
        offset += len(image)
    if offset != n or images_mm is None:
        raise RuntimeError(f"Sample cache read {offset} of {n} samples.")
    images_mm.flush()
    del images_mm
    dtype = np.result_type(*(chunk.dtype for chunk in mask_chunks))
    masks_mm = np.lib.format.open_memmap(
        tmp / "masks.npy", mode="w+", dtype=dtype, shape=(n, *mask_chunks[0].shape[1:])
    )
    offset = 0
    for chunk in mask_chunks:
        masks_mm[offset : offset + len(chunk)] = chunk
        offset += len(chunk)
    masks_mm.flush()
    del masks_mm
    doys = _combine_doys(date_chunks, n)
    if doys is not None:
        np.save(tmp / "doys.npy", doys.numpy())
    (tmp / "complete").write_text(
        json.dumps({"samples": n, "created": time.time(), "doy": doys is not None})
    )
    tmp.rename(directory)


def _dead_lock_owner(lock: Path) -> int | None:
    """Return the PID that took ``lock`` if it was on this host and has exited, else ``None``."""
    try:
        host, pid = (lock / "owner").read_text().split()
    except (OSError, ValueError):  # allow-except: owner missing or partly written
        return None
    if host != socket.gethostname():
        return None
    return int(pid) if _pid_exited(int(pid)) else None


def _pid_exited(pid: int) -> bool:
    """Return whether no process with ``pid`` is running on this host."""
    if sys.platform == "win32":
        # os.kill(pid, 0) would call TerminateProcess on Windows, so query the process instead.
        import ctypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return ctypes.get_last_error() == 87  # ERROR_INVALID_PARAMETER: no such process
        try:
            code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value != 259  # STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:  # allow-except: no such process, so the build has exited
        return True
    except PermissionError:  # allow-except: the PID exists but belongs to another user
        return False
    return False


def _open_disk(
    dataset: Dataset[Any], directory: Path, num_workers: int
) -> tuple[np.ndarray, np.ndarray, torch.Tensor | None]:
    """Return memory maps for ``directory``, building them under a lock if needed."""
    lock = directory.with_name(f"{directory.name}.lock")
    while not (directory / "complete").exists():
        try:
            lock.mkdir(parents=True)
        except FileExistsError:  # allow-except: another build holds the lock; wait or recover it
            dead = _dead_lock_owner(lock)
            if dead is not None:
                logger.warning("Removing sample cache lock %s left by exited PID %d", lock, dead)
                shutil.rmtree(
                    directory.with_name(f"{directory.name}.tmp-{dead}"), ignore_errors=True
                )
                shutil.rmtree(lock, ignore_errors=True)
                continue
            if time.time() - lock.stat().st_mtime > _LOCK_STALE_SECONDS:
                raise RuntimeError(
                    f"Sample cache lock {lock} is older than {_LOCK_STALE_SECONDS} s; remove it "
                    "if no other run is building this cache."
                ) from None
            time.sleep(10)
            continue
        (lock / "owner").write_text(f"{socket.gethostname()} {os.getpid()}\n")
        try:
            if not (directory / "complete").exists():
                logger.info(
                    "Building sample cache %s (%d samples)",
                    directory,
                    len(cast(Sized, dataset)),
                )
                _build_disk(dataset, directory, num_workers)
        finally:
            shutil.rmtree(lock, ignore_errors=True)
    metadata = json.loads((directory / "complete").read_text())
    doys = torch.from_numpy(np.load(directory / "doys.npy")) if metadata.get("doy") else None
    return (
        np.load(directory / "images.npy", mmap_mode="r"),
        np.load(directory / "masks.npy", mmap_mode="r"),
        doys,
    )


class CachedSamples(Dataset[dict[str, torch.Tensor]]):
    """Serve ``{"image", "mask"}`` samples from cached arrays or tensors.

    Images and masks independently accept NumPy arrays or Torch tensors.

    Args:
        images: Cached image array or tensor of shape ``(N, ...)``.
        masks: Cached mask array or tensor of shape ``(N, H, W)``.
        doys: Optional cached day-of-year tensor aligned with ``images``.
    """

    def __init__(
        self,
        images: np.ndarray | torch.Tensor,
        masks: np.ndarray | torch.Tensor,
        *,
        doys: torch.Tensor | None = None,
    ) -> None:
        if len(images) != len(masks):
            raise ValueError(f"{len(images)} images but {len(masks)} masks.")
        self.images = images
        self.masks = masks
        if doys is not None and len(doys) != len(images):
            raise ValueError("Sample cache date count must match the image count.")
        self.doys = doys

    def __len__(self) -> int:
        return len(self.images)

    @override
    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        image, mask = self.images[index], self.masks[index]
        if isinstance(image, np.ndarray):
            image = torch.from_numpy(np.array(image))
        if isinstance(mask, np.ndarray):
            mask = torch.from_numpy(np.array(mask))
        sample = {"image": image, "mask": mask.float() if mask.is_floating_point() else mask.long()}
        if self.doys is not None:
            sample["doy"] = self.doys[index]
        return sample

    @property
    def nbytes(self) -> int:
        """Return the cached bytes."""
        return (0 if self.doys is None else self.doys.numel() * self.doys.element_size()) + sum(
            a.nbytes if isinstance(a, np.ndarray) else a.numel() * a.element_size()
            for a in (self.images, self.masks)
        )


class DeviceBatchLoader:
    """Yield batches of device-resident samples in the order a ``DataLoader`` would.

    Mirrors ``DataLoader(shuffle=...)`` RNG use: each epoch first draws the loader's base seed from
    the global generator, then ``RandomSampler`` draws its own seed, so shuffles match exactly.

    Args:
        images: Device-resident image tensor of shape ``(N, ...)``.
        masks: Device-resident mask tensor of shape ``(N, H, W)``.
        batch_size: Number of samples per yielded batch.
        shuffle: Whether to shuffle sample indices each epoch.
        doys: Optional device-resident day-of-year tensor aligned with ``images``.
    """

    def __init__(
        self,
        images: torch.Tensor,
        masks: torch.Tensor,
        *,
        batch_size: int,
        shuffle: bool,
        doys: torch.Tensor | None = None,
    ) -> None:
        self.images, self.masks = images, masks
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.dataset = range(len(images))
        self.doys = doys

    def __len__(self) -> int:
        return -(-len(self.images) // self.batch_size)

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        torch.empty((), dtype=torch.int64).random_()  # DataLoader iterator base seed
        sampler = RandomSampler(self.dataset) if self.shuffle else SequentialSampler(self.dataset)
        for indices in BatchSampler(sampler, self.batch_size, drop_last=False):
            index = torch.as_tensor(indices, device=self.images.device)
            mask = self.masks[index]
            sample = {
                "image": self.images[index],
                "mask": mask.float() if mask.is_floating_point() else mask.long(),
            }
            if self.doys is not None:
                sample["doy"] = self.doys[index]
            yield sample


type BatchLoader = DataLoader[Any] | DeviceBatchLoader


def cache_loader(  # noqa: PLR0913 - one entry point for every mode
    loader: DataLoader[Any],
    *,
    mode: SampleCacheMode,
    identity: dict[str, object],
    cache_dir: Path,
    device: torch.device,
    num_workers: int,
) -> BatchLoader:
    """Return a loader that serves the same batches as ``loader`` from a sample cache.

    Args:
        loader: Uncached loader; its dataset, batch size, and shuffle setting are reused.
        mode: ``disk``, ``host``, or ``gpu`` (``none`` returns ``loader``).
        identity: Run settings that determine the samples (dataset, split, bands, size, ...).
        cache_dir: Root for ``disk`` caches.
        device: Training device for ``gpu``.
        num_workers: Workers used to read the dataset while building the cache.
    """
    if mode == "none":
        return loader
    dataset = loader.dataset
    shuffle = isinstance(loader.sampler, RandomSampler)
    batch_size = int(loader.batch_size or 1)
    started = time.perf_counter()
    if mode == "disk":
        directory = Path(cache_dir).expanduser() / cache_key(dataset, identity)
        images, masks, doys = _open_disk(dataset, directory, num_workers)
    elif mode in ("host", "gpu"):
        images, masks, doys = _materialize(dataset, num_workers)
    else:
        raise ValueError(f"Unknown sample cache mode {mode!r}.")
    cached = CachedSamples(images, masks, doys=doys)
    logger.info(
        "Sample cache %s: %d samples, %.1f MiB, ready in %.1f s",
        mode,
        len(cached),
        cached.nbytes / 2**20,
        time.perf_counter() - started,
    )
    if mode == "gpu":
        if not isinstance(images, torch.Tensor) or not isinstance(masks, torch.Tensor):
            raise TypeError("GPU sample cache needs materialized tensors.")
        return DeviceBatchLoader(
            images.to(device),
            masks.to(device),
            batch_size=batch_size,
            shuffle=shuffle,
            doys=None if doys is None else doys.to(device),
        )
    return DataLoader(
        cached,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
