"""Label listings shared by dataset wrappers."""

from typing import cast

import numpy as np
from torch.utils.data import Dataset
from torchvision.datasets import ImageFolder


def image_folder_labels(dataset: Dataset) -> np.ndarray:
    """Return the class index of every sample of a torchvision ``ImageFolder`` in index order."""
    return np.asarray(cast(ImageFolder, dataset).targets, dtype=np.int64)
