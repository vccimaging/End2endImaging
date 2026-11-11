"""Base image sensor: exposure, photoelectrons, analog and digital gain, noise, and ADC.

The base ``Sensor`` holds the pixel model shared by all sensors. With its
defaults it is ideal: no noise and no ADC, raw is the normalized signal in
[0, 1]. ``RGBSensor`` adds a Bayer color filter array and ``MonoSensor`` a
monochrome response. The ISP is separate (``src.isp``); ``Camera`` pairs this
sensor with ``GammaISP``.

Note: This sensor model is used in various renderers, including Blender, for
physically-based camera simulation.
"""

import json
import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

# Photons per lux*s per um^2 for 555 nm light, where 1 lux = 1/683 W/m^2.
_PLANCK = 6.62607015e-34  # J*s
_SPEED_OF_LIGHT = 2.99792458e8  # m/s
PHOTONS_PER_LUX_S_UM2 = (1 / 683) / (_PLANCK * _SPEED_OF_LIGHT / 555e-9) * 1e-12  # ~4.09e3

# Config keys of the gain and noise model
NOISE_KEYS = (
    "quantum_efficiency",
    "full_well",
    "read_noise_pre_gain",
    "read_noise_post_gain",
    "analog_gain_max",
)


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
    """Image sensor: sensor-plane illuminance [lux] to raw digital numbers [DN].

    Pixel model, per pixel:

    1. **Photoelectrons.** An exposure ``H = E * t`` [lux*s] gives on average
       ``H * electrons_per_lux_s`` electrons, with Poisson shot noise, up to the
       full well ``full_well`` [e-].
    2. **Read noise before the gain**, ``read_noise_pre_gain`` [e- rms]: pixel
       source follower and readout, input referred.
    3. **Analog gain** ``g_a``. At unity gain the system gain is
       ``K = (white_level - black_level) / full_well`` [DN/e-], so the full
       well fills the ADC at base ISO.
    4. **Read noise after the gain**, ``read_noise_post_gain`` [DN rms]: ADC
       and downstream electronics. Analog gain does not amplify it.
    5. **ADC**: offset by the black level, quantized, clipped to
       ``[0, white_level]``.
    6. **Digital gain** ``g_d`` on the digital numbers, quantized again, so its
       output levels are ``g_d`` DN apart.

    ISO sets the total gain ``g_a * g_d = ISO / iso_base``. Analog gain covers
    it up to ``analog_gain_max``, digital gain the rest. Below base ISO the
    analog gain stays at 1 and the digital gain is below 1, so the raw white
    point is below ``white_level``.

    Raw noise variance above the black level [DN^2], for signal ``S`` [DN]:
    ``K g_a g_d S + (K g_a g_d read_noise_pre_gain)^2 + (g_d read_noise_post_gain)^2``,
    plus quantization (``g_d^2 / 12``).

    Sensitivity: the saturation-based ISO (ISO 12232) fixes the normalized
    signal per lux, :meth:`exposure_gain`. The electrons per lux follow from
    either ``iso_base`` or ``quantum_efficiency`` and the pixel area, and the
    other one is derived:
    ``electrons_per_lux_s = iso_base * exposure_calib * full_well / 78``.
    Without a full well the sensor counts no electrons: no shot noise, and no
    read noise before the gain.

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
    - ``res`` and ``size``: pixel resolution and physical size. They must be
      settable: ``Camera.set_sensor`` assigns them.
    - ``to(device)``: move the sensor to a device.

    The other methods (``response_curve``, ``color_filter``, ``gains``,
    ``read_out``) are the capture stages; subclasses override them.

    Attributes:
        size (tuple): Physical sensor size (W, H) [mm].
        res (tuple): Pixel resolution (W, H).
        pixel_size (float): Physical pixel pitch [mm], ``size[0] / res[0]``;
            follows ``size`` and ``res``. A base ISO derived from
            ``quantum_efficiency`` is fixed at construction, and the full
            well does not follow a later geometry change.
        exposure_calib (float): Multiplier on the ISO 12232 saturation-based
            exposure model, to match a camera's own ISO rating (SOS/REI).
        bit (int or None): ADC bit depth. ``None``: no ADC, raw in [0, 1].
        nbit_max (int or None): Maximum digital number ``2**bit - 1``.
        black_level (float): Black level pedestal [DN].
        bayer_pattern (str or None): Bayer pattern, ``None`` without a CFA.
        iso_base (float): ISO at unity gain.
        quantum_efficiency (float or None): Effective quantum efficiency, if given.
        full_well (float or None): Full well capacity [e-].
        read_noise_pre_gain (float): Read noise before the analog gain [e- rms].
        read_noise_post_gain (float): Read noise after the analog gain [DN rms].
        analog_gain_max (float or None): Maximum analog gain; ``None`` is unlimited.

    Example:
        >>> sensor = Sensor(size=(8.0, 6.0), res=(4000, 3000))
        >>> sensor = Sensor.from_config("sensor.json")
    """

    def __init__(
        self,
        size=(8.0, 6.0),
        res=(4000, 3000),
        exposure_calib=1.0,
        bit=None,
        black_level=0,
        iso_base=None,
        quantum_efficiency=None,
        full_well=None,
        read_noise_pre_gain=0.0,
        read_noise_post_gain=0.0,
        analog_gain_max=None,
    ):
        """Initialize a sensor. The defaults give an ideal sensor.

        Args:
            size (tuple, optional): Physical sensor size (W, H) [mm].
                Defaults to ``(8.0, 6.0)``.
            res (tuple, optional): Pixel resolution (W, H).
                Defaults to ``(4000, 3000)``.
            exposure_calib (float, optional): Exposure calibration multiplier.
                Defaults to ``1.0``.
            bit (int, optional): ADC bit depth. Defaults to ``None``: no ADC,
                raw in [0, 1].
            black_level (float, optional): Black level [DN]. Defaults to 0.
            iso_base (float, optional): ISO at unity gain. Defaults to 100, or
                derived from ``quantum_efficiency``.
            quantum_efficiency (float, optional): Effective quantum efficiency:
                electrons per photon of 555 nm light, folding in the color
                filter, fill factor, and scene spectrum, so a datasheet peak QE
                is only an order of magnitude. With it, the pixel area sets the
                electron count and ``iso_base`` is derived. Defaults to None.
            full_well (float, optional): Full well capacity [e-]. Defaults to
                None: no electron counting, so no shot noise.
            read_noise_pre_gain (float, optional): Read noise before the analog
                gain [e- rms]. Needs ``full_well``. Defaults to 0.
            read_noise_post_gain (float, optional): Read noise after the analog
                gain [DN rms]. Defaults to 0.
            analog_gain_max (float, optional): Maximum analog gain; digital gain
                covers higher ISOs. Defaults to None (unlimited).

        Raises:
            ValueError: If the gain and noise parameters are inconsistent: both
                ``iso_base`` and ``quantum_efficiency``, ``quantum_efficiency``
                or ``read_noise_pre_gain`` without ``full_well``, or
                ``analog_gain_max`` below 1.
        """
        super().__init__()

        # Sensor size and resolution
        self.size = size
        self.res = res

        # Exposure
        self.exposure_calib = exposure_calib

        # ADC and raw format
        self.bit = bit
        self.nbit_max = 2**bit - 1 if bit is not None else None
        self.black_level = black_level
        self.bayer_pattern = None

        # Gain and noise
        if quantum_efficiency is not None:
            if iso_base is not None:
                raise ValueError(
                    "Give quantum_efficiency or iso_base, not both: the base ISO "
                    "follows from the quantum efficiency, pixel area, and full well."
                )
            if full_well is None:
                raise ValueError("quantum_efficiency needs full_well to set the base ISO.")
            pixel_area = (self.pixel_size * 1e3) ** 2  # um^2
            electrons_per_lux_s = quantum_efficiency * pixel_area * PHOTONS_PER_LUX_S_UM2
            iso_base = 78.0 * electrons_per_lux_s / (full_well * exposure_calib)
        if read_noise_pre_gain and full_well is None:
            raise ValueError("read_noise_pre_gain [e-] needs full_well to convert electrons to DN.")
        if analog_gain_max is not None and analog_gain_max < 1:
            raise ValueError(f"analog_gain_max must be at least 1, got {analog_gain_max}.")
        self.iso_base = iso_base if iso_base is not None else 100
        self.quantum_efficiency = quantum_efficiency
        self.full_well = full_well
        self.read_noise_pre_gain = read_noise_pre_gain
        self.read_noise_post_gain = read_noise_post_gain
        self.analog_gain_max = analog_gain_max

    @classmethod
    def from_config(cls, sensor_file):
        """Create an ideal Sensor from a JSON config file.

        Reads only the geometry and ISO calibration; the ADC and noise keys
        are for ``RGBSensor`` and ``MonoSensor``.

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
            iso_base=config.get("iso_base"),
        )

    @staticmethod
    def noise_config(config, full_scale):
        """Gain and noise keyword arguments from a sensor config dict.

        Reads the keys in ``NOISE_KEYS`` and ``iso_base``. A missing key turns
        its term off: no full well means no shot noise, and missing read noise
        is zero. Configs with the older DN-domain keys
        (``shot_noise_std_alpha``, ``read_noise_std``, both at base ISO) are
        converted: the system gain is ``K = alpha^2`` [DN/e-], so ``full_well =
        full_scale / K`` and ``read_noise_pre_gain = read_noise_std / K``.

        Args:
            config (dict): Sensor config.
            full_scale (float): ``white_level - black_level`` [DN].

        Returns:
            dict: Keyword arguments for the sensor constructor.

        Raises:
            ValueError: If old keys cannot be converted: ``shot_noise_std_beta``
                is nonzero, or ``read_noise_std`` is given without
                ``shot_noise_std_alpha``.
        """
        kwargs = {
            "iso_base": config.get("iso_base"),
            "quantum_efficiency": None,
            "full_well": None,
            "read_noise_pre_gain": 0.0,
            "read_noise_post_gain": 0.0,
            "analog_gain_max": None,
        }
        if any(key in config for key in NOISE_KEYS):
            kwargs.update({key: config[key] for key in NOISE_KEYS if key in config})
            return kwargs
        if not any(key in config for key in ("read_noise_std", "shot_noise_std_alpha", "shot_noise_std_beta")):
            return kwargs

        alpha = config.get("shot_noise_std_alpha", 0.0)
        read_noise = config.get("read_noise_std", 0.0)
        if config.get("shot_noise_std_beta", 0.0):
            raise ValueError(
                "shot_noise_std_beta has no physical equivalent; set full_well and "
                "read_noise_pre_gain instead."
            )
        if alpha == 0:
            if read_noise:
                raise ValueError(
                    "read_noise_std without shot_noise_std_alpha cannot be converted to "
                    "electrons; set full_well and read_noise_pre_gain instead."
                )
            kwargs.update(full_well=None, read_noise_pre_gain=0.0, read_noise_post_gain=0.0)
            return kwargs
        system_gain = alpha**2  # DN per electron at base ISO
        kwargs.update(
            full_well=full_scale / system_gain,
            read_noise_pre_gain=read_noise / system_gain,
            read_noise_post_gain=0.0,
        )
        return kwargs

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
    def pixel_size(self):
        """Physical pixel pitch [mm]."""
        return self.size[0] / self.res[0]

    @property
    def white_level(self):
        """Raw value at full scale [DN]: ``2**bit - 1``, or 1.0 without an ADC."""
        return self.nbit_max if self.bit is not None else 1.0

    @property
    def raw_format(self):
        """Format of the captured raw data.

        Returns:
            RawFormat: Black level, white level, and Bayer pattern.
        """
        return RawFormat(
            black_level=self.black_level,
            white_level=self.white_level,
            bayer_pattern=self.bayer_pattern,
        )

    @property
    def electrons_per_lux_s(self):
        """Mean photoelectrons per pixel per lux*s of exposure, or None without a full well."""
        if self.full_well is None:
            return None
        return self.iso_base * self.exposure_calib * self.full_well / 78.0

    # ===============================
    # Exposure and capture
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

    def capture(self, irradiance, exposure_time, iso, noise=True):
        """Capture a raw image from sensor-plane illuminance.

        Args:
            irradiance: Sensor-plane illuminance [lux], shape (B, C, H, W).
            exposure_time (float or Tensor): Exposure time [s], scalar or (B,).
            iso (float or Tensor): ISO, scalar or (B,).
            noise (bool, optional): Add sensor noise. Defaults to True.

        Returns:
            img_raw: Raw image in digital numbers, e.g. Bayer (B, 1, H, W).
        """
        iso = torch.as_tensor(iso, dtype=irradiance.dtype, device=irradiance.device)
        gain = self.exposure_gain(exposure_time, iso)
        gain = torch.as_tensor(gain, dtype=irradiance.dtype, device=irradiance.device)
        return self.capture_normalized(irradiance * gain.reshape(-1, 1, 1, 1), iso, noise=noise)

    def capture_normalized(self, signal, iso, noise=True):
        """Capture a raw image from a normalized signal, for capture without a lux level.

        The signal is the exposure in units of full scale at this ISO: 1.0
        saturates. ISO then sets the electron count, so the noise, but not the
        mean signal.

        Args:
            signal: Normalized signal, e.g. linear camera RGB, shape (B, C, H, W).
            iso (float or Tensor): ISO, scalar or (B,).
            noise (bool, optional): Add sensor noise. Defaults to True.

        Returns:
            img_raw: Raw image in digital numbers, e.g. Bayer (B, 1, H, W).
        """
        iso = torch.as_tensor(iso, dtype=signal.dtype, device=signal.device)
        return self.read_out(self.color_filter(signal), iso, noise=noise)

    # ===============================
    # Capture stages
    # ===============================
    def response_curve(self, img):
        """Spectral response of the pixels. Default is identity (linear response).

        Args:
            img: Irradiance or normalized signal, shape (B, C, H, W).

        Returns:
            Tensor: Pixel response, shape (B, C, H, W).
        """
        return img

    def color_filter(self, img):
        """Spectral response and color filter array sampling: the signal each pixel sees.

        Args:
            img: Irradiance or normalized signal, shape (B, C, H, W).

        Returns:
            Tensor: Per-pixel signal, e.g. (B, 1, H, W) for a Bayer sensor.
        """
        return self.response_curve(img)

    def gains(self, iso):
        """Split the total gain ``ISO / iso_base`` into analog and digital gain.

        Analog gain covers it from 1 up to ``analog_gain_max``; digital gain is
        the rest, below 1 for ISO below base.

        Args:
            iso (Tensor): ISO, scalar or (B,).

        Returns:
            tuple: ``(g_a, g_d)``, tensors shaped like ``iso``.
        """
        gain = iso / self.iso_base
        g_max = self.analog_gain_max if self.analog_gain_max is not None else math.inf
        g_a = gain.clamp(1.0, g_max)
        return g_a, gain / g_a

    def read_out(self, signal, iso, noise=True):
        """Pixel readout: normalized signal to raw digital numbers.

        Photoelectrons with shot noise and full well, read noise before the
        gain, analog gain, read noise after the gain, ADC, then digital gain.
        Quantization uses a straight-through gradient, so the raw image is
        differentiable in the signal.

        Args:
            signal: Per-pixel signal, the fraction of full scale at this ISO,
                shape (B, C, H, W).
            iso (Tensor): ISO, scalar or (B,).
            noise (bool, optional): Add sensor noise. Defaults to True.

        Returns:
            img_raw: Raw image in digital numbers, range [0, white_level].

        Raises:
            ValueError: If ``read_noise_pre_gain`` is set without ``full_well``.
        """
        g_a, g_d = self.gains(iso)
        g_a = g_a.to(signal.dtype).reshape(-1, 1, 1, 1)
        g_d = g_d.to(signal.dtype).reshape(-1, 1, 1, 1)
        full_well = self.full_well

        # Analog signal, as a fraction of ADC full scale (digital gain comes later).
        # Charge is non-negative; one electron is g_a / full_well of full scale.
        s = (signal / g_d).clamp(min=0.0)
        if noise and full_well is not None:
            electrons = s * (full_well / g_a)
            electrons = torch.poisson(electrons.detach()) + (electrons - electrons.detach())
            s = electrons * (g_a / full_well)
        s = torch.minimum(s, g_a)  # full well
        if noise and self.read_noise_pre_gain:
            if full_well is None:
                raise ValueError("read_noise_pre_gain [e-] needs full_well to convert electrons to DN.")
            s = s + torch.randn_like(s) * (self.read_noise_pre_gain * g_a / full_well)

        # Analog-to-digital conversion
        black_level, white_level = self.black_level, self.white_level
        raw = s * (white_level - black_level) + black_level
        if noise and self.read_noise_post_gain:
            raw = raw + torch.randn_like(raw) * self.read_noise_post_gain
        raw = self._quantize(raw)

        # Digital gain on the digital numbers
        return self._quantize(black_level + g_d * (raw - black_level))

    def _quantize(self, raw):
        """Round to whole DN (straight-through gradient) and clip to [0, white_level]."""
        if self.bit is not None:
            raw = torch.round(raw).detach() + (raw - raw.detach())
        return raw.clamp(0.0, self.white_level)
