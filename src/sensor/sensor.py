"""Minimal base sensor class.

This provides the simplest sensor model: size, resolution, and exposure.
For sensors with noise models and bit depth, use MonoSensor or RGBSensor.
The ISP is separate (``src.isp``); ``Camera`` pairs this sensor with ``GammaISP``.

Note: This sensor model is used in various renderers, including Blender, for
physically-based camera simulation.
"""

import json
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn


@dataclass(frozen=True)
class RawFormat:
    """Format of the raw data a sensor captures, for the ISP that reads it.

    Attributes:
        black_level (float): Raw value of zero signal [DN].
        white_level (float): Raw value at full scale [DN].
        bayer_pattern (str or None): Bayer pattern of the color filter array,
            e.g. ``"rggb"``. ``None`` for sensors without one.
    """

    black_level: float
    white_level: float
    bayer_pattern: Optional[str] = None


class Sensor(nn.Module):
    """Minimal image sensor.

    The simplest sensor model: records physical size and resolution, and maps
    sensor-plane illuminance to a linear raw signal with no noise or ADC.  For
    a sensor with noise simulation and a Bayer color filter array use
    [`RGBSensor`][src.sensor.rgb_sensor.RGBSensor].

    Interface: ``Camera`` uses only these members, so a new sensor model needs
    to provide them and can change everything else freely.

    - ``capture(irradiance, exposure_time, iso)``: sensor-plane illuminance
      [lux] to raw [DN].
    - ``capture_normalized(signal, iso)``: the same from a normalized signal
      (1.0 at full scale), for capture without a lux level.
    - ``exposure_gain(exposure_time, iso)``: normalized signal per lux, for
      auto exposure.
    - ``raw_format``: black level, white level, and color filter array of
      the raw data.
    - ``res`` and ``size``: pixel resolution and physical size.
    - ``to(device)``: move the sensor to a device.

    The other methods (``expose``, ``response_curve``, ``linrgb2raw``,
    ``simu_noise``) are the capture stages; subclasses override them.

    Attributes:
        size (tuple): Physical sensor size (W, H) [mm].
        res (tuple): Pixel resolution (W, H).
        pixel_size (float): Physical pixel pitch [mm], ``size[0] / res[0]``.
        exposure_calib (float): Multiplier on the ISO 12232 saturation-based
            exposure model, to match a camera's own ISO rating (SOS/REI).

    Example:
        >>> sensor = Sensor(size=(8.0, 6.0), res=(4000, 3000))
        >>> sensor = Sensor.from_config("sensor.json")
    """

    def __init__(self, size=(8.0, 6.0), res=(4000, 3000), exposure_calib=1.0):
        """Initialize a minimal sensor.

        Args:
            size (tuple, optional): Physical sensor size (W, H) [mm].
                Defaults to ``(8.0, 6.0)``.
            res (tuple, optional): Pixel resolution (W, H).
                Defaults to ``(4000, 3000)``.
            exposure_calib (float, optional): Exposure calibration multiplier.
                Defaults to ``1.0``.
        """
        super().__init__()

        # Sensor size and resolution
        self.size = size
        self.res = res
        self.pixel_size = size[0] / res[0]  # mm per pixel

        # Exposure
        self.exposure_calib = exposure_calib

    @classmethod
    def from_config(cls, sensor_file):
        """Create a Sensor from a JSON config file.

        Args:
            sensor_file: Path to JSON sensor config file.

        Returns:
            Sensor instance.
        """
        with open(sensor_file, "r") as f:
            config = json.load(f)

        return cls(
            size=config.get("sensor_size", (8.0, 6.0)),
            res=config.get("sensor_res", (4000, 3000)),
            exposure_calib=config.get("exposure_calib", 1.0),
        )

    def to(self, device):
        """Move the sensor to a device.

        Args:
            device: Target device (e.g. ``torch.device("cuda")``).

        Returns:
            Sensor: This sensor instance, for call chaining.
        """
        self.device = device
        return self

    @property
    def raw_format(self):
        """Format of the captured raw data: linear [0, 1], no color filter array.

        Returns:
            RawFormat: ``black_level`` 0, ``white_level`` 1, no Bayer pattern.
        """
        return RawFormat(black_level=0.0, white_level=1.0)

    # ===============================
    # Exposure
    # ===============================
    def exposure_gain(self, exposure_time, iso):
        """Normalized raw signal per lux of sensor-plane illuminance.

        Exposure is ``H = E * t`` [lux*s]. With ISO 12232 saturation-based
        speed, ``H_sat = 78 / ISO`` fills the full scale, so the normalized raw
        signal is ``H * ISO / 78``.

        Args:
            exposure_time (float or Tensor): Exposure time t [s], scalar or (B,).
            iso (float or Tensor): ISO, scalar or (B,).

        Returns:
            gain: Scalar or (B,) tensor [1 / lux].
        """
        return exposure_time * iso * self.exposure_calib / 78.0

    def expose(self, irradiance, exposure_time, iso):
        """Convert sensor-plane illuminance to the normalized raw signal, with saturation.

        Args:
            irradiance: Sensor-plane illuminance E [lux], shape (B, C, H, W).
            exposure_time (float or Tensor): Exposure time [s], scalar or (B,).
            iso (float or Tensor): ISO, scalar or (B,).

        Returns:
            img_raw: Normalized raw signal, shape (B, C, H, W), range [0, 1].
        """
        gain = self.exposure_gain(exposure_time, iso)
        gain = torch.as_tensor(gain, dtype=irradiance.dtype, device=irradiance.device)
        return torch.clamp(irradiance * gain.reshape(-1, 1, 1, 1), 0.0, 1.0)

    def capture(self, irradiance, exposure_time, iso, noise=True):
        """Capture a raw image from sensor-plane illuminance, quantizing once.

        Exposure and saturation, color filter sampling, optional noise, then ADC.

        Args:
            irradiance: Sensor-plane illuminance [lux], shape (B, C, H, W).
            exposure_time (float or Tensor): Exposure time [s], scalar or (B,).
            iso (float or Tensor): ISO, scalar or (B,).
            noise (bool, optional): Add sensor noise. Defaults to True.

        Returns:
            img_raw: Raw image in digital numbers, e.g. Bayer (B, 1, H, W).
        """
        iso = torch.as_tensor(iso, dtype=irradiance.dtype, device=irradiance.device)
        raw = self.linrgb2raw(self.expose(irradiance, exposure_time, iso), quantize=not noise)
        return self.simu_noise(raw, iso) if noise else raw

    def capture_normalized(self, signal, iso, noise=True):
        """Capture a raw image from a normalized signal, for capture without a lux level.

        The signal maps linearly to the raw range, 1.0 at full scale, so ISO only
        sets the noise level. Unlike :meth:`capture`, values above 1.0 are not
        clipped before noise, and the clean raw image is quantized before noise
        is added. This keeps the legacy (no lux) data that trained models used.

        Args:
            signal: Normalized raw signal, e.g. linear camera RGB, shape (B, C, H, W).
            iso (float or Tensor): ISO, scalar or (B,).
            noise (bool, optional): Add sensor noise. Defaults to True.

        Returns:
            img_raw: Raw image in digital numbers, e.g. Bayer (B, 1, H, W).
        """
        iso = torch.as_tensor(iso, dtype=signal.dtype, device=signal.device)
        raw = self.linrgb2raw(signal)
        return self.simu_noise(raw, iso) if noise else raw

    def response_curve(self, img_irr):
        """Apply response curve to the irradiance image to get the raw image.

        Default is identity (linear response).

        Args:
            img_irr: Irradiance image

        Returns:
            img_raw: Raw image
        """
        return img_irr

    def linrgb2raw(self, img_linear, quantize=True):
        """Convert linear RGB image to raw sensor space.

        For the base Sensor, raw is the linear image itself (identity).

        Args:
            img_linear: Tensor of shape (B, C, H, W), range [0, 1].
            quantize: Unused; the base sensor has no ADC.

        Returns:
            img_raw: Tensor of shape (B, C, H, W), range [0, 1].
        """
        return img_linear

    def simu_noise(self, img, iso=None):
        """Simulate sensor noise.

        Default is identity (no noise).

        Args:
            img: Input image
            iso: Unused.

        Returns:
            img: Same image unchanged
        """
        return img
