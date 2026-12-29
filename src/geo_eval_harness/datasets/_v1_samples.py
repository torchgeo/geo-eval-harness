"""Partition lookup and sample decoding shared by the GeoBench V1 HDF5 and shard readers."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch


def read_split_ids(dataset_dir: Path, partition: str, split: str) -> list[str]:
    """Return the sample ids that a partition of the dataset in *dataset_dir* lists for *split*.

    Raises:
        ValueError: If a non-default partition has no file, or the file has no such split.
        FileNotFoundError: If the default partition has no file.
    """
    partition_file = dataset_dir / f"{partition}_partition.json"
    if not partition_file.exists():
        if partition != "default":
            raise ValueError(f"Unknown partition {partition!r}: {partition_file} not found")
        raise FileNotFoundError(f"Partition file not found: {partition_file}")
    with open(partition_file) as f:
        partition_data = json.load(f)
    if split not in partition_data:
        raise ValueError(
            f"Split '{split}' not found in partition. Available: {list(partition_data.keys())}"
        )
    return partition_data[split]


def band_key(band_name: str, available: list[str], where: str | Path) -> str:
    """Return the stored key that holds *band_name*.

    Temporal datasets (e.g. m-forestnet) suffix band names with dates, so the first key that
    starts with the name is used when none equals it.

    Raises:
        KeyError: If no stored key matches; the message names the sample as *where*.
    """
    if band_name in available:
        return band_name
    matching = [key for key in available if key.startswith(band_name)]
    if not matching:
        raise KeyError(f"Band '{band_name}' not found in {where}. Available: {available[:5]}...")
    return matching[0]


def build_sample(
    bands: list[np.ndarray],
    label: object,
    sample_id: str,
    transform: Callable[[dict[str, Any]], dict[str, Any]] | None,
) -> dict[str, Any]:
    """Stack *bands* into a float32 image, convert *label* to a tensor, and apply *transform*.

    A list label becomes a float32 multi-hot tensor and a scalar label a long tensor.
    """
    image = torch.from_numpy(np.stack(bands, axis=0).astype(np.float32))
    label_arr = np.asarray(label)
    if label_arr.ndim > 0:
        label_t = torch.from_numpy(label_arr.astype(np.float32))
    else:
        label_t = torch.tensor(label_arr.item(), dtype=torch.long)
    sample: dict[str, Any] = {"image": image, "label": label_t, "sample_id": sample_id}
    return sample if transform is None else transform(sample)
