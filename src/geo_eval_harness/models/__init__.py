"""Benchmark model implementations and exports."""

from ._input_units import InputUnit
from ._normalization import NormalizationStrategy
from .anysat import AnySatBenchModel
from .clip_vision import CLIPVisionBench
from .crossearth_sar import CrossEarthSARBench
from .eosfm import EoSFMBenchModel
from .handcrafted import HandcraftedBench
from .image_stats import ImageStatsBench
from .interface import BenchModel
from .mmearth import MMEarthBench
from .olmoearth import OlmoEarthBenchModel
from .openaerial_sar_l import OpenAerialSARLargeBench
from .ramen import RamenBench
from .rcf import RCFBench, RCFModelSettings
from .sam3 import SAM3Encoder
from .satmaepp import SatMAEPPBench, SatMAEPPSentinelBench
from .segmentation_heads import (
    ConvBlockHead,
    DPTHead,
    FPNHead,
    LinearHead,
    NeckedHead,
    PatchLinearHead,
    UNetHead,
    UPerNetHead,
    ViTNeck,
)
from .skysense import SkySenseHRBench
from .smarties import SmartiesBench
from .terrafm import TerraFMBench
from .terratorch_models import (
    TerraTorchClayBench,
    TerraTorchPrithviBench,
    TerraTorchTerraMindBench,
)
from .tessera import TesseraBenchModel
from .thor import ThorBenchModel
from .timm import TimmModelSettings, TimmPatchBenchModel
from .torchgeo_models import (
    TorchGeoCromaBench,
    TorchGeoDEOBench,
    TorchGeoDOFABench,
    TorchGeoEarthLocBench,
    TorchGeoPanopticonBench,
    TorchGeoResNetBench,
    TorchGeoScaleMAEBench,
    TorchGeoSwinBench,
    TorchGeoViTBench,
)
from .universat import UniverSatBenchModel

__all__: list[str] = [
    "AnySatBenchModel",
    "BenchModel",
    "CLIPVisionBench",
    "ConvBlockHead",
    "CrossEarthSARBench",
    "DPTHead",
    "EoSFMBenchModel",
    "FPNHead",
    "HandcraftedBench",
    "ImageStatsBench",
    "InputUnit",
    "LinearHead",
    "MMEarthBench",
    "NeckedHead",
    "NormalizationStrategy",
    "OlmoEarthBenchModel",
    "OpenAerialSARLargeBench",
    "PatchLinearHead",
    "RCFBench",
    "RCFModelSettings",
    "RamenBench",
    "SAM3Encoder",
    "SatMAEPPBench",
    "SatMAEPPSentinelBench",
    "SkySenseHRBench",
    "SmartiesBench",
    "TerraFMBench",
    "TerraTorchClayBench",
    "TerraTorchPrithviBench",
    "TerraTorchTerraMindBench",
    "TesseraBenchModel",
    "ThorBenchModel",
    "TimmModelSettings",
    "TimmPatchBenchModel",
    "TorchGeoCromaBench",
    "TorchGeoDEOBench",
    "TorchGeoDOFABench",
    "TorchGeoEarthLocBench",
    "TorchGeoPanopticonBench",
    "TorchGeoResNetBench",
    "TorchGeoScaleMAEBench",
    "TorchGeoSwinBench",
    "TorchGeoViTBench",
    "UNetHead",
    "UPerNetHead",
    "UniverSatBenchModel",
    "ViTNeck",
]
