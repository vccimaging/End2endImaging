"""Minimal base sensor class.

This provides the simplest sensor model: size, resolution, and gamma-only ISP.
For sensors with noise models and bit depth, use MonoSensor or RGBSensor.

Note: This sensor model is used in various renderers, including Blender, for
physically-based camera simulation.
"""

import json

import torch
import torch.nn as nn

from end2end_imaging.sensor.isp_modules.gamma_correction import GammaCorrection


class Sensor(nn.Module):
    """Minimal image sensor with gamma-only ISP.

    The simplest sensor model: records physical size and resolution, and
    applies only a gamma correction in the ISP forward pass.  For a sensor
    with noise simulation and Bayer demosaicing use
    [`RGBSensor`][end2end_imaging.sensor.rgb_sensor.RGBSensor].

    Attributes:
        size (tuple): Physical sensor size (W, H) [mm].
        res (tuple): Pixel resolution (W, H).
        pixel_size (float): Physical pixel pitch [mm], ``size[0] / res[0]``.
        exposure_calib (float): Multiplier on the ISO 12232 saturation-based
            exposure model, to match a camera's own ISO rating (SOS/REI).
        isp (nn.Sequential): ISP pipeline (``GammaCorrection`` by default).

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

        # ISP: gamma correction only
        self.isp = nn.Sequential(
            GammaCorrection(),
        )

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
        """Move the sensor and its ISP pipeline to a device.

        Args:
            device: Target device (e.g. ``torch.device("cuda")``).

        Returns:
            Sensor: This sensor instance, for call chaining.
        """
        self.device = device
        self.isp.to(device)
        return self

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

    def response_curve(self, img_irr):
        """Apply response curve to the irradiance image to get the raw image.

        Default is identity (linear response).

        Args:
            img_irr: Irradiance image

        Returns:
            img_raw: Raw image
        """
        return img_irr

    def unprocess(self, img):
        """Inverse ISP: convert sRGB image back to linear RGB.

        Args:
            img: Tensor of shape (B, C, H, W), range [0, 1] in sRGB space.

        Returns:
            img_linear: Tensor of shape (B, C, H, W), range [0, 1] in linear space.
        """
        # Inverse gamma correction (isp[0] is GammaCorrection)
        return self.isp[0].reverse(img)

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
