"""RGB sensor with a Bayer color filter array."""

import json

import torch

from .cfa import check_pattern, mosaic
from .sensor import Sensor, _Default


class RGBSensor(Sensor):
    """RGB Bayer-pattern sensor.

    Simulates image capture from sensor-plane illuminance to n-bit raw data:

    1. **Spectral integration**: optional per-channel spectral response.
    2. **Bayer mosaic**: pixel-level color filtering to a single-channel raw
       image (``src.sensor.cfa``).
    3. **Pixel readout**: photoelectrons with shot noise, read noise, analog
       gain, ADC, and digital gain, from the base
       [`Sensor`][src.sensor.sensor.Sensor].

    The ISP is separate: ``Camera`` pairs this sensor with an
    [`InvertibleISP`][src.isp.classical.pipeline.InvertibleISP] built from the
    same config file. Packing the Bayer raw for a network is on the ISP side
    too (``src.isp.bayer2rggb``), read from ``raw_format``.

    Attributes:
        bayer_pattern (str): Bayer pattern (e.g. ``"rggb"``).
        wavelengths (list or None): Wavelengths of the spectral responses [nm].

    See [`Sensor`][src.sensor.sensor.Sensor] for the ADC, gain, and noise
    attributes.
    """

    def __init__(
        self,
        size=(36.0, 24.0),
        res=(5472, 3648),
        bit=10,
        black_level=64,
        bayer_pattern="rggb",
        iso_base=None,
        quantum_efficiency=None,
        full_well=_Default(6000.0),
        read_noise_pre_gain=_Default(3.0),
        read_noise_post_gain=0.0,
        analog_gain_max=None,
        noise_profile=None,
        wavelengths=None,
        red_response=None,
        green_response=None,
        blue_response=None,
        exposure_calib=1.0,
    ):
        """Initialize an RGB sensor.

        The default noise (6000 e- full well, 3 e- read noise, 10 bits) is
        about that of a small-pixel sensor.

        Args:
            size (tuple): Sensor physical size in mm (W, H). Default (36.0, 24.0).
            res (tuple): Sensor resolution in pixels (W, H). Default (5472, 3648).
            bit (int): ADC bit depth. Default 10.
            black_level (int): Black level [DN]. Default 64.
            bayer_pattern (str): Bayer pattern e.g. "rggb". Default "rggb".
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
            wavelengths (list): Wavelengths.
            red_response (list): Red channel spectral response.
            green_response (list): Green channel spectral response.
            blue_response (list): Blue channel spectral response.
            exposure_calib (float): Exposure calibration multiplier. Default 1.0.

        Raises:
            ValueError: If ``bayer_pattern`` is not one of the supported
                patterns, or the gain and noise parameters are inconsistent.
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
        self.bayer_pattern = check_pattern(bayer_pattern)

        # Spectral response curves
        self.wavelengths = wavelengths
        if self.wavelengths is not None:
            green_sum = sum(green_response)
            self.red_response = torch.tensor(red_response) / green_sum
            self.green_response = torch.tensor(green_response) / green_sum
            self.blue_response = torch.tensor(blue_response) / green_sum

    @classmethod
    def from_config(cls, sensor_file):
        """Create an RGBSensor from a JSON config file.

        Args:
            sensor_file: Path to JSON sensor config file.

        Returns:
            RGBSensor instance.
        """
        with open(sensor_file, "r") as f:
            config = json.load(f)

        bit, black_level = config["bit"], config["black_level"]
        return cls(
            size=config["sensor_size"],
            res=config["sensor_res"],
            bit=bit,
            black_level=black_level,
            bayer_pattern=config.get("bayer_pattern", "rggb"),
            wavelengths=config.get("wavelengths", None),
            red_response=config.get("red_spectral_response", None),
            green_response=config.get("green_spectral_response", None),
            blue_response=config.get("blue_spectral_response", None),
            exposure_calib=config.get("exposure_calib", 1.0),
            **cls.noise_config(config, full_scale=2**bit - 1 - black_level),
        )

    def to(self, device):
        """Move the sensor and its spectral-response tensors to a device.

        Args:
            device: Target device (e.g. ``torch.device("cuda")``).

        Returns:
            RGBSensor: This sensor instance, for call chaining.
        """
        super().to(device)
        if self.wavelengths is not None:
            self.red_response = self.red_response.to(device)
            self.green_response = self.green_response.to(device)
            self.blue_response = self.blue_response.to(device)
        return self

    def response_curve(self, img_spectral):
        """Apply the R, G, B spectral responses.

        A spectral image (one channel per sample of ``wavelengths``) is projected
        onto the R, G, B responses. Linear camera RGB, which ``Camera`` provides,
        passes through unchanged.

        Args:
            img_spectral: Spectral image (B, N_wavelengths, H, W) or linear camera
                RGB (B, 3, H, W).

        Returns:
            img_rgb: Camera RGB, shape (B, 3, H, W).

        Reference:
            [1] Spectral Sensitivity Estimation Without a Camera. ICCP 2023.
            [2] https://github.com/COLOR-Lab-Eilat/Spectral-sensitivity-estimation
        """
        if self.wavelengths is not None and img_spectral.shape[1] == len(self.wavelengths):
            img_raw = torch.zeros(
                (
                    img_spectral.shape[0],
                    3,
                    img_spectral.shape[2],
                    img_spectral.shape[3],
                ),
                device=img_spectral.device,
            )
            img_raw[:, 0, :, :] = (
                img_spectral * self.red_response.view(1, -1, 1, 1)
            ).sum(dim=1)
            img_raw[:, 1, :, :] = (
                img_spectral * self.green_response.view(1, -1, 1, 1)
            ).sum(dim=1)
            img_raw[:, 2, :, :] = (
                img_spectral * self.blue_response.view(1, -1, 1, 1)
            ).sum(dim=1)
        else:
            assert img_spectral.shape[1] == 3, (
                "Input must be linear camera RGB (3 channels) or have one channel per wavelength"
            )
            img_raw = img_spectral

        return img_raw

    def color_filter(self, img):
        """Spectral response, then Bayer mosaic sampling.

        Args:
            img: Linear camera RGB (B, 3, H, W), or a spectral image with one
                channel per sample of ``wavelengths``.

        Returns:
            Tensor: Bayer mosaic, shape (B, 1, H, W).
        """
        return mosaic(self.response_curve(img), self.bayer_pattern)
