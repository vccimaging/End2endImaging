"""End2endImaging: differentiable optics, sensor, ISP, and vision for end-to-end imaging.

Subpackages:
    deeplens: Differentiable optics (vendored from DeepLens).
    sensor: Image sensors: exposure, color filter sampling, noise, ADC.
    isp: Image signal processing, classical pipelines and neural ISPs.
    vision: Computer vision models (e.g. depth estimation).
    trainer: Datasets and loss functions for training.

``vision`` and ``trainer`` are not imported here, so ``import src`` does not
pull in their dependencies; import them explicitly.
"""

import torch


def init_device():
    """Initialize and return the default compute device (CUDA, MPS, or CPU)."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        device_name = torch.cuda.get_device_name(0)
        print(f"Using CUDA: {device_name} for End2endImaging")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        device_name = "Apple MPS"
        print("Using MPS (Apple Silicon) for End2endImaging")
    else:
        device = torch.device("cpu")
        device_name = "CPU"
        print("Using CPU for End2endImaging")
    return device


# deeplens (optics). Its __all__ includes init_device, which replaces the
# definition above.
from . import deeplens as _deeplens
from .deeplens import *
from .deeplens.geolens_pkg import create_lens

# camera and 3A
from .camera import AutoExposure, AutoFocus, AutoWhiteBalance, Camera

# sensor
from .sensor import MonoSensor, RGBSensor, Sensor

# isp
from .isp import (
    DWDN,
    GammaISP,
    InvertibleISP,
    MonoISP,
    NAFNet,
    OpenISP,
    Restormer,
    SimpleISP,
    UNet,
)

__all__ = [
    *_deeplens.__all__,
    "create_lens",
    "Camera",
    "AutoExposure",
    "AutoWhiteBalance",
    "AutoFocus",
    "Sensor",
    "MonoSensor",
    "RGBSensor",
    "GammaISP",
    "MonoISP",
    "SimpleISP",
    "InvertibleISP",
    "OpenISP",
    "NAFNet",
    "UNet",
    "Restormer",
    "DWDN",
]
