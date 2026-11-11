"""End2endImaging: differentiable optics, sensor, ISP, and vision for end-to-end imaging.

Subpackages:
    deeplens: Differentiable optics (vendored from DeepLens).
    sensor: Image sensors: exposure, color filter sampling, noise, ADC.
    isp: Image signal processing, classical pipelines and neural ISPs.
    vision: Computer vision models (e.g. depth estimation).
    trainer: Datasets and loss functions for training.

The names below are exported lazily: each is imported from its subpackage on
first use. So ``import src.sensor`` loads only the sensor, not the optics,
and ``from src import Camera`` still works. ``vision`` and ``trainer`` are not
exported; import them explicitly.
"""

import importlib

# Exported name -> subpackage that defines it. Every other public name comes
# from deeplens (optics), including ``init_device`` and the lens classes.
_EXPORTS = {
    "create_lens": ".deeplens.geolens_pkg",
    # camera and 3A
    "Camera": ".camera",
    "AutoExposure": ".camera",
    "AutoWhiteBalance": ".camera",
    "AutoFocus": ".camera",
    # sensor
    "Sensor": ".sensor",
    "MonoSensor": ".sensor",
    "RGBSensor": ".sensor",
    # isp
    "GammaISP": ".isp",
    "MonoISP": ".isp",
    "SimpleISP": ".isp",
    "InvertibleISP": ".isp",
    "OpenISP": ".isp",
    "NAFNet": ".isp",
    "UNet": ".isp",
    "Restormer": ".isp",
    "DWDN": ".isp",
    "NeuralISP": ".isp",
    "Unprocess": ".isp",
}

# Subpackages, so ``import src; src.sensor`` works without importing them all.
_SUBPACKAGES = {"deeplens", "sensor", "isp", "camera", "vision", "trainer", "utils"}


def __getattr__(name):
    """Import an exported name from its subpackage on first access (PEP 562)."""
    if name == "__all__":
        value = [*importlib.import_module(".deeplens", __name__).__all__, *_EXPORTS]
    elif name in _SUBPACKAGES:
        value = importlib.import_module(f".{name}", __name__)
    elif name in _EXPORTS:
        value = getattr(importlib.import_module(_EXPORTS[name], __name__), name)
    elif name.startswith("__"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    else:
        deeplens = importlib.import_module(".deeplens", __name__)
        if name not in deeplens.__all__:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
        value = getattr(deeplens, name)
    globals()[name] = value
    return value
