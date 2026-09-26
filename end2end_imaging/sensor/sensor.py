"""Minimal base sensor class.

This provides the simplest sensor model: size, resolution, and gamma-only ISP.
For sensors with noise models and bit depth, use MonoSensor or RGBSensor.

Note: This sensor model is used in various renderers, including Blender, for
physically-based camera simulation.
"""

import json
import math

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
        ae_target (float): Auto-exposure target for the mean metered raw
            signal, normalized to full scale.
        isp (nn.Sequential): ISP pipeline (``GammaCorrection`` by default).

    Example:
        >>> sensor = Sensor(size=(8.0, 6.0), res=(4000, 3000))
        >>> sensor = Sensor.from_config("sensor.json")
    """

    def __init__(self, size=(8.0, 6.0), res=(4000, 3000), exposure_calib=1.0, ae_target=0.113):
        """Initialize a minimal sensor.

        Args:
            size (tuple, optional): Physical sensor size (W, H) [mm].
                Defaults to ``(8.0, 6.0)``.
            res (tuple, optional): Pixel resolution (W, H).
                Defaults to ``(4000, 3000)``.
            exposure_calib (float, optional): Exposure calibration multiplier.
                Defaults to ``1.0``.
            ae_target (float, optional): Auto-exposure target mean raw signal.
                Defaults to ``0.113``, the reflected-light meter equation
                (K = 12.5, lens transmittance 0.9) under the saturation-based
                ISO model.
        """
        super().__init__()

        # Sensor size and resolution
        self.size = size
        self.res = res
        self.pixel_size = size[0] / res[0]  # mm per pixel

        # Exposure
        self.exposure_calib = exposure_calib
        self.ae_target = ae_target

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
            ae_target=config.get("ae_target", 0.113),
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
    def exposure_gain(self, fnum, exposure_time, iso, transmittance=0.9):
        """Normalized raw signal per unit scene luminance [1 / (cd/m^2)].

        Sensor-plane exposure of an on-axis scene point with luminance L is
        ``H = pi * L * T * t / (4 * N^2)`` [lux*s]. With ISO 12232
        saturation-based speed, ``H_sat = 78 / ISO`` fills the full scale, so
        the normalized raw signal is ``H * ISO / 78``.

        Args:
            fnum (float): Lens F-number N.
            exposure_time (float or Tensor): Exposure time t [s], scalar or (B,).
            iso (float or Tensor): ISO, scalar or (B,).
            transmittance (float, optional): Lens transmittance T. Defaults to 0.9.

        Returns:
            gain: Scalar or (B,) tensor.
        """
        return (
            math.pi * transmittance * exposure_time * iso * self.exposure_calib
            / (4 * fnum**2 * 78.0)
        )

    def expose(self, luminance, fnum, exposure_time, iso, transmittance=0.9):
        """Convert scene luminance to the normalized raw signal, with saturation.

        Relative illumination (cos^4 falloff, vignetting) is not modeled.

        Args:
            luminance: Scene luminance [cd/m^2], shape (B, C, H, W). For a
                Lambertian scene, ``reflectance * lux / pi``.
            fnum (float): Lens F-number.
            exposure_time (float or Tensor): Exposure time [s], scalar or (B,).
            iso (float or Tensor): ISO, scalar or (B,).
            transmittance (float, optional): Lens transmittance. Defaults to 0.9.

        Returns:
            img_raw: Normalized raw signal, shape (B, C, H, W), range [0, 1].
        """
        gain = self.exposure_gain(fnum, exposure_time, iso, transmittance)
        gain = torch.as_tensor(gain, dtype=luminance.dtype, device=luminance.device)
        return torch.clamp(luminance * gain.reshape(-1, 1, 1, 1), 0.0, 1.0)

    def auto_exposure(
        self,
        luminance,
        fnum,
        iso=None,
        exposure_time=None,
        transmittance=0.9,
        time_range=(1 / 8000, 1.0),
        iso_range=(100, 25600),
    ):
        """Auto exposure: solve for the missing one of ISO and exposure time.

        - ISO priority: pass ``iso``, returns the exposure time.
        - Shutter priority: pass ``exposure_time``, returns the ISO.

        Meters the mean of the green channel (the ISO reference) before
        saturation, targeting ``ae_target``. The raw signal is linear in
        ``t * ISO``, so the solve is closed-form.

        Args:
            luminance: Scene luminance at the sensor [cd/m^2], shape (B, C, H, W).
            fnum (float): Lens F-number.
            iso (float or Tensor, optional): ISO, scalar or (B,).
            exposure_time (float or Tensor, optional): Exposure time [s], scalar or (B,).
            transmittance (float, optional): Lens transmittance. Defaults to 0.9.
            time_range (tuple, optional): Shutter limits (min, max) [s].
                Defaults to ``(1/8000, 1.0)``.
            iso_range (tuple, optional): ISO limits (min, max).
                Defaults to ``(100, 25600)``.

        Returns:
            Exposure time [s] (ISO priority) or ISO (shutter priority), shape (B,).

        Raises:
            ValueError: If not exactly one of ``iso`` and ``exposure_time`` is given.
        """
        if (iso is None) == (exposure_time is None):
            raise ValueError("Pass exactly one of iso (ISO priority) or exposure_time (shutter priority).")
        metered = luminance[:, 1] if luminance.shape[1] == 3 else luminance.mean(dim=1)
        metered = metered.mean(dim=(-2, -1))  # (B,)
        # Exposure product t * ISO that brings the metered mean to ae_target
        product = self.ae_target / (metered * self.exposure_gain(fnum, 1.0, 1.0, transmittance) + 1e-12)
        if iso is None:
            return (product / exposure_time).clamp(*iso_range)
        return (product / iso).clamp(*time_range)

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

    def linrgb2raw(self, img_linear):
        """Convert linear RGB image to raw sensor space.

        For the base Sensor, raw is the linear image itself (identity).

        Args:
            img_linear: Tensor of shape (B, C, H, W), range [0, 1].

        Returns:
            img_raw: Tensor of shape (B, C, H, W), range [0, 1].
        """
        return img_linear

    def simu_noise(self, img):
        """Simulate sensor noise.

        Default is identity (no noise).

        Args:
            img: Input image

        Returns:
            img: Same image unchanged
        """
        return img
