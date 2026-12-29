"""fMoW pretraining statistics shared by SatMAE++ and DEO."""

#: fMoW-RGB channel statistics on the ``[0, 1]`` display scale. SatMAE++ applies them to BGR
#: channels and DEO to RGB channels, each as its upstream does.
FMOW_RGB_MEAN = [0.4182007312774658, 0.4214799106121063, 0.3991275727748871]
FMOW_RGB_STD = [0.28774282336235046, 0.27541765570640564, 0.2764017581939697]

#: fMoW-Sentinel ``(mean, std)`` in Sentinel-2 DN, in the SatMAE++ checkpoint's band order
#: (techmn/satmae_pp, util/datasets.py).
FMOW_S2_DN_STATS: dict[str, tuple[float, float]] = {
    "blue": (1184.3824625, 650.2842772),
    "green": (1120.77120066, 712.12507725),
    "red": (1136.26026392, 965.23119807),
    "rededge1": (1263.73947144, 948.9819932),
    "rededge2": (1645.40315151, 1108.06650639),
    "rededge3": (1846.87040806, 1258.36394548),
    "nir": (1762.59530783, 1233.1492281),
    "nir_narrow": (1972.62420416, 1364.38688993),
    "swir1": (1732.16362238, 1310.36996126),
    "swir2": (1247.91870117, 1087.6020813),
}
