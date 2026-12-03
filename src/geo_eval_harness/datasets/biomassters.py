"""BioMassters (GeoBench V2) above-ground biomass regression."""

from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar, override

import rasterio
import torch
from torch.utils.data import Dataset

from ._transforms import select_bands
from .base import BandSpec, TargetNormalization
from .geobench_v2 import _V2Dataset, v2_checksums

#: Channels stored in each sensor's GeoTIFF, in :attr:`BioMassters.bands` order.
_SENSOR_CHANNELS: dict[str, int] = {"s1": 4, "s2": 10}

#: Upstream ``tortilla:data_split`` name of each harness split.
_SPLITS: dict[str, str] = {"train": "train", "val": "validation", "test": "test"}


def _read_raster(row: Any, index: int) -> torch.Tensor:
    with rasterio.open(row.read(index)) as src:
        return torch.from_numpy(src.read()).float()


class BioMasstersDataset(Dataset[dict[str, Any]]):
    """Read the first S1 and S2 acquisitions and the AGB target of each chip.

    Matches the GeoBench V2 loader in ``allenai/olmoearth_pretrain``: one time step (the
    first stored S1 and S2 frames), S1 no-data (``-9999`` and NaN) set to 0, and the first 10
    S2 channels. Targets are AGB in Mg/ha.

    Args:
        files: Every tortilla part of the pinned release.
        split: Upstream split name.
        sensors: Sensors to read, in channel order.
        transform: Optional callable applied to each sample dict.
    """

    def __init__(
        self,
        files: list[Path],
        split: str,
        sensors: list[str],
        transform: Callable[..., Any] | None,
    ) -> None:
        import tacoreader

        frame = tacoreader.load([str(path) for path in files])
        self.frame = frame[frame["tortilla:data_split"] == split].reset_index(drop=True)
        self.sensors = sensors
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame)

    @override
    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.frame.read(index)
        modality = row["modality"]
        channels = []
        for sensor in self.sensors:
            image = _read_raster(row, row[modality == sensor.upper()].index[0])
            if sensor == "s1":
                image = image.nan_to_num(0.0)
                image[image == -9999] = 0.0
            channels.append(image[: _SENSOR_CHANNELS[sensor]])
        target = _read_raster(row, row[modality == "AGBM"].index[0]).squeeze(0)
        sample = {"image": torch.cat(channels), "mask": target}
        return self.transform(sample) if self.transform is not None else sample


class BioMassters(_V2Dataset):
    """Sentinel-1/2 above-ground biomass pixelwise regression on 256 x 256 chips.

    Reads the pinned 7-part ``aialliance/biomassters`` release directly (see
    ``BioMasstersDataset``) instead of the ``geobenchv2`` loader, whose released file list
    predates that release. Splits come from the ``tortilla:data_split`` column: the original
    BioMassters test chips, and a random 20% of the original training chips for validation.
    Targets are above-ground biomass in Mg/ha. Training min-max scales them with the train
    split's range and z-scores them with the train split's statistics of the scaled targets.
    """

    name = "biomassters"
    task = "pixelwise_regression"
    num_classes = 1
    target_normalization: ClassVar[TargetNormalization] = TargetNormalization(
        minimum=0.0, maximum=10580.74945552826, mean=0.006044740993691617, std=0.006854097091542737
    )
    rgb_bands: ClassVar[list[str]] = ["b04", "b03", "b02"]
    split_sizes: ClassVar[dict[str, int]] = {"train": 4011, "val": 1739, "test": 2776}

    # fmt: off
    bands: ClassVar[list[BandSpec]] = [
        BandSpec("s1", "vv_asc", "VV_asc", mean=-10.210574, std=4.686783, min=-24.999998, max=27.661867, unit="db"),
        BandSpec("s1", "vh_asc", "VH_asc", mean=-16.246777, std=7.049084, min=-62.392056, max=21.486423, unit="db"),
        BandSpec("s1", "vv_desc", "VV_desc", mean=-10.160239, std=4.753582, min=-24.999996, max=29.11237, unit="db"),
        BandSpec("s1", "vh_desc", "VH_desc", mean=-16.178427, std=7.192081, min=-59.308067, max=20.250189, unit="db"),
        BandSpec("s2", "b02", "B02", mean=2058.0605, std=2772.8562, min=0, max=19938, wavelength_um=0.49),
        BandSpec("s2", "b03", "B03", mean=1962.2748, std=2582.9854, min=0, max=18984, wavelength_um=0.56),
        BandSpec("s2", "b04", "B04", mean=1976.1279, std=2660.7744, min=0, max=17780, wavelength_um=0.665),
        BandSpec("s2", "b05", "B05", mean=2247.4155, std=2692.4055, min=0, max=17462, wavelength_um=0.705),
        BandSpec("s2", "b06", "B06", mean=2639.3289, std=2556.0774, min=0, max=17119, wavelength_um=0.74),
        BandSpec("s2", "b07", "B07", mean=2676.5549, std=2445.801, min=0, max=16960, wavelength_um=0.783),
        BandSpec("s2", "b08", "B08", mean=2813.3523, std=2548.4727, min=0, max=16813, wavelength_um=0.842),
        BandSpec("s2", "b8a", "B8A", mean=2724.071, std=2371.0293, min=0, max=16664, wavelength_um=0.865),
        BandSpec("s2", "b11", "B11", mean=814.90594, std=993.0785, min=0, max=15442, wavelength_um=1.61),
        BandSpec("s2", "b12", "B12", mean=614.97876, std=843.7815, min=0, max=15250, wavelength_um=2.19),
    ]
    # fmt: on

    @override
    def get_dataset(
        self,
        split: str,
        *,
        partition: str = "default",
        bands: tuple[str, ...] | None = None,
        transform: Callable[..., Any] | None = None,
        time_steps: int | None = None,
    ) -> Dataset[Any]:
        """Return raw float32 values for the selected bands and the scaled AGB target."""
        if partition != "default":
            raise ValueError(f"{type(self).__name__} supports only the default partition")
        if time_steps not in (None, 1):
            raise ValueError(f"{self.name} loads one time step; drop time_steps.")
        specs = self.select_band_specs(bands)
        sensors = [s for s in _SENSOR_CHANNELS if any(spec.sensor == s for spec in specs)]
        loaded = [spec for spec in self.bands if spec.sensor in sensors]
        root = self.data_root() / self.name
        files = [root / name for name in sorted(v2_checksums(self.name))]
        missing = [path for path in files if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"{self.name}: missing {', '.join(map(str, missing))}")
        return BioMasstersDataset(
            files,
            _SPLITS[self.check_split(split)],
            sensors,
            select_bands([loaded.index(spec) for spec in specs], len(loaded), transform),
        )
