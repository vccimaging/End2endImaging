"""Monochrome sensor.

Example: infrared sensor
"""

import json

import torch

from .sensor import Sensor, _Default


class MonoSensor(Sensor):
    """Monochrome sensor: one spectral response, no color filter array.

    The pixel readout (photoelectrons, read noise, analog and digital gain,
    ADC) is the base [`Sensor`][src.sensor.sensor.Sensor]'s. ``Camera`` pairs
    it with ``MonoISP`` (black level compensation and gamma).
    """

    def __init__(
        self,
        bit=10,
        black_level=64,
        size=(8.0, 6.0),
        res=(4000, 3000),
        iso_base=None,
        quantum_efficiency=None,
        full_well=_Default(6000.0),
        read_noise_pre_gain=_Default(3.0),
        read_noise_post_gain=0.0,
        analog_gain_max=None,
        noise_profile=None,
        wavelengths=None,
        spectral_response=None,
        exposure_calib=1.0,
    ):
        """Initialize a monochrome sensor.

        Args:
            bit (int): ADC bit depth. Default 10.
            black_level (float): Black level [DN]. Default 64.
            size (tuple): Sensor physical size in mm (W, H). Default (8.0, 6.0).
            res (tuple): Sensor resolution in pixels (W, H). Default (4000, 3000).
            iso_base (float): ISO at unity gain. Default 100, or derived from
                ``quantum_efficiency``.
            quantum_efficiency (float): Effective quantum efficiency, see
                [`Sensor`][src.sensor.sensor.Sensor]. Default None.
            full_well (float): Full well capacity [e-]. Default 6000.
            read_noise_pre_gain (float): Read noise before the analog gain
                [e- rms]. Default 3.0.
            read_noise_post_gain (float): Read noise after the analog gain
                [DN rms]. Default 0.0.
            analog_gain_max (float): Maximum analog gain. Default None (unlimited).
            noise_profile (NoiseProfile or callable): Calibrated raw noise
                statistics, in place of the pixel noise model; the default
                full well and read noise are then dropped. See
                [`Sensor`][src.sensor.sensor.Sensor]. Default None.
            wavelengths (list, optional): Wavelengths for spectral response.
            spectral_response (list, optional): Spectral response values.
            exposure_calib (float): Exposure calibration multiplier. Default 1.0.

        Raises:
            ValueError: If the gain and noise parameters are inconsistent.
        """
        super().__init__(
            size=size,
            res=res,
            exposure_calib=exposure_calib,
            bit=bit,
            black_level=black_level,
            iso_base=iso_base,
            quantum_efficiency=quantum_efficiency,
            full_well=full_well,
            read_noise_pre_gain=read_noise_pre_gain,
            read_noise_post_gain=read_noise_post_gain,
            analog_gain_max=analog_gain_max,
            noise_profile=noise_profile,
        )

        # Spectral response curve
        self.wavelengths = wavelengths
        if self.wavelengths is not None:
            response = torch.tensor(spectral_response, dtype=torch.float32)
            self.spectral_response = response / response.sum()

    @classmethod
    def from_config(cls, sensor_file):
        """Create a MonoSensor from a JSON config file.

        Args:
            sensor_file: Path to JSON sensor config file.

        Returns:
            MonoSensor instance.
        """
        with open(sensor_file, "r") as f:
            config = json.load(f)

        spectral_response = config.get("spectral_response", None)
        wavelengths = config.get("wavelengths", None) if spectral_response is not None else None
        bit, black_level = config.get("bit", 10), config.get("black_level", 64)

        return cls(
            size=config.get("sensor_size", (8.0, 6.0)),
            res=config.get("sensor_res", (4000, 3000)),
            bit=bit,
            black_level=black_level,
            wavelengths=wavelengths,
            spectral_response=spectral_response,
            exposure_calib=config.get("exposure_calib", 1.0),
            **cls.noise_config(config, full_scale=2**bit - 1 - black_level),
        )

    def to(self, device):
        """Move the sensor and its spectral response to a device.

        Args:
            device: Target device (e.g. ``torch.device("cuda")``).

        Returns:
            MonoSensor: This sensor instance, for call chaining.
        """
        super().to(device)
        if self.wavelengths is not None:
            self.spectral_response = self.spectral_response.to(device)
        return self

    def response_curve(self, img_spectral):
        """Apply spectral response curve to get a monochrome image.

        A spectral image (one channel per sample of ``wavelengths``) is weighted
        by the spectral response. Other input, such as the linear camera RGB that
        ``Camera`` provides, is averaged across channels.

        Args:
            img_spectral: Spectral image (B, N_wavelengths, H, W), or RGB (B, 3, H, W).

        Returns:
            img_mono: Monochrome image, (B, 1, H, W)
        """
        if self.wavelengths is not None and img_spectral.shape[1] == len(self.wavelengths):
            img_raw = (
                img_spectral * self.spectral_response.view(1, -1, 1, 1)
            ).sum(dim=1, keepdim=True)
        else:
            if img_spectral.shape[1] == 1:
                img_raw = img_spectral
            else:
                # Average across channels as fallback
                img_raw = img_spectral.mean(dim=1, keepdim=True)

        return img_raw
