# `src` Package Structure

This document outlines the file structure of the `src` package (End2endImaging).

## Top-Level

-   **`__init__.py`**: Package entry point. Exports `init_device()`, the optics API from `deeplens`, `Camera` and the 3A controllers, the sensor classes, and the ISP pipelines and networks. `vision` and `trainer` are not imported here; import them explicitly.

-   **`camera.py`**: `Camera` combines a lens, a sensor, an ISP, and 3A into an image simulator for end-to-end training. It owns the ISP and applies the settings that 3A picks. The 3A controllers live in the same file: `AutoExposure` (exposure time and ISO, applied to the sensor), `AutoWhiteBalance` (white balance gains, for the ISP), and `AutoFocus` (focus distance, applied to the lens). They choose settings and never modify pixels.

-   **`utils.py`**: General-purpose utilities (image I/O, batch metrics like PSNR/SSIM, normalization, video creation, logging, seeding).

## `deeplens/`

Differentiable optics: lens models (`GeoLens`, `HybridLens`, `DiffractiveLens`, `DefocusLens`, `PSFNetLens`), surfaces, materials, ray and wave optics, and image simulation. Vendored from [DeepLens](https://github.com/vccimaging/DeepLens); see [deeplens/README.md](deeplens/README.md).

## `sensor/`

Image sensors: exposure, color filter sampling, noise, and ADC. Sensors do not hold an ISP.

-   `sensor.py`, `mono_sensor.py`, `rgb_sensor.py`: Sensor implementations.
-   `cfa.py`: Color filter array: the Bayer layout and mosaic sampling.

## `isp/`

Image signal processing, from raw captures to display images. See [isp/README.md](isp/README.md).

-   `classical/`: ISP stages (demosaic, white balance, gamma, etc.) and pipelines (`SimpleISP`, `InvertibleISP`, `MonoISP`, `GammaISP`, `OpenISP`).
-   `neural/`: Neural ISPs (UNet, NAFNet, Restormer, SwinIR, DWDN).

## `vision/`

Computer vision models. See [vision/README.md](vision/README.md).

-   `depth/`: Depth estimation (`DepthAnythingV2Estimator`).

## `trainer/`

Training utilities. See [trainer/README.md](trainer/README.md).

-   `dataset.py`: Dataset classes and download helpers.
-   `loss/`: Loss functions (PSNR, SSIM, perceptual).

## Module boundaries

Imports inside `src/` are relative, and each subpackage may only import the ones listed below. `test/test_module_boundaries.py` enforces this.

| Module | May import |
|---|---|
| `deeplens`, `sensor`, `vision`, `trainer`, `utils` | nothing else in `src` |
| `isp` | `sensor` (the color filter array layout) |
| `camera` | `deeplens`, `sensor`, `isp` |
