# `src` Package Structure

This document outlines the file structure of the `src` package (End2endImaging).

## Top-Level

-   **`__init__.py`**: Package entry point. Exports `init_device()`, the optics API from `deeplens`, `Camera` and the 3A controllers, the sensor classes, and the ISP pipelines and networks. Exports are lazy: each name is imported from its subpackage on first use, so `import src.sensor` loads only the sensor. `vision` and `trainer` are not exported; import them explicitly.

-   **`camera.py`**: `Camera` combines a lens, a sensor, an ISP, and 3A into an image simulator for end-to-end training. It owns the ISP and applies the settings that 3A picks.
    -   **Parts.** The sensor and the ISP are built separately. The sensor comes from the config and `sensor_type` (`sensor.SENSOR_TYPES`) or is passed in (`sensor=`). The ISP is the sensor model's default (`default_isp`), built from the sensor's `raw_format` and the config's `"isp"` calibration section, or is passed in (`isp=`).
    -   **Scenes.** `Camera.unprocess` builds them from sRGB images. It is a fixed copy of the ISP's calibration (`Unprocess`), and it can be replaced (`unprocess=`). Augmenting `camera.isp` for a loss leaves the scenes and the reported white balance gains unchanged.
    -   **Geometry.** The sensor holds the size and resolution. `Camera.set_sensor(res, size)` is the one place to change them, and the lens follows. The 3A controllers live in the same file: `AutoExposure` (exposure time and ISO, applied to the sensor), `AutoWhiteBalance` (white balance gains, for the ISP), and `AutoFocus` (focus distance, applied to the lens). They choose settings and never modify pixels.

-   **`utils.py`**: General-purpose utilities (image I/O, batch metrics like PSNR/SSIM, normalization, video creation, logging, seeding).

## `deeplens/`

Differentiable optics: lens models (`GeoLens`, `HybridLens`, `DiffractiveLens`, `DefocusLens`, `PSFNetLens`), surfaces, materials, ray and wave optics, and image simulation. Vendored from [DeepLens](https://github.com/vccimaging/DeepLens); see [deeplens/README.md](deeplens/README.md).

## `sensor/`

Image sensors: exposure, color filter sampling, noise, and ADC. Sensors do not hold an ISP, and the sensor package imports nothing else in `src`, so it can be developed and tested on its own.

-   `sensor.py`, `mono_sensor.py`, `rgb_sensor.py`: Sensor implementations.
-   `cfa.py`: Color filter array: the Bayer layout and mosaic sampling.

`Camera` uses only this interface, defined on the base `Sensor`:

| Member | Purpose |
|---|---|
| `capture(irradiance, exposure_time, iso)` | Sensor-plane illuminance [lux] to raw [DN] |
| `capture_normalized(signal, iso)` | The same from a normalized signal (1.0 at full scale), without a lux level |
| `exposure_gain(exposure_time, iso)` | Normalized signal per lux, for auto exposure |
| `raw_format` | `RawFormat`: black level, white level, and Bayer pattern of the raw data |
| `res`, `size` | Pixel resolution and physical size; settable, since `Camera.set_sensor` assigns them |
| `to(device)` | Move the sensor to a device |

The capture stages (`response_curve`, `color_filter`, `gains`, `read_out`) are internal: a new sensor model can change them without touching `Camera`. Packing the raw data for a network is on the ISP side (`isp.pack_input`). The pixel model (photoelectrons, analog and digital gain, noise, ADC), the calibrated noise profiles that can replace its noise, and the config keys are described in [sensor/README.md](sensor/README.md).

## `isp/`

Image signal processing, from raw captures to display images. See [isp/README.md](isp/README.md).

-   `classical/`: ISP stages (demosaic, white balance, gamma, etc.) and pipelines (`SimpleISP`, `InvertibleISP`, `MonoISP`, `GammaISP`, `OpenISP`).
-   `neural/`: Neural ISPs (UNet, NAFNet, Restormer, SwinIR, DWDN), the network input format (`pack_input`, `bayer2rggb`, `rggb2bayer`), and `NeuralISP`: a network with its input format and a finishing classical ISP.

## `vision/`

Computer vision models. See [vision/README.md](vision/README.md).

-   `depth/`: Depth estimation (`DepthAnythingV2Estimator`).

## `trainer/`

Training utilities. See [trainer/README.md](trainer/README.md).

-   `dataset.py`: Dataset classes and download helpers.
-   `loss/`: Loss functions (PSNR, SSIM, perceptual).

## Module boundaries

Imports inside `src/` are relative, and each subpackage may only import the ones listed below. `test/test_module_boundaries.py` enforces this in three ways: the import statements in each file, the modules that importing each subpackage actually loads, and the sensor members `camera.py` uses (only the interface above).

| Module | May import |
|---|---|
| `deeplens`, `sensor`, `vision`, `trainer`, `utils` | nothing else in `src` |
| `isp` | `sensor` (the color filter array layout) |
| `camera` | `deeplens`, `sensor`, `isp` |
