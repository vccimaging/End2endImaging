"""
Tests for src/sensor/ - Sensor classes, 3A controllers, and Camera capture.
"""

import json
import math
import os

import pytest
import torch

from src.sensor.sensor import PHOTONS_PER_LUX_S_UM2, RawFormat, Sensor
from src.sensor.mono_sensor import MonoSensor
from src.sensor.rgb_sensor import RGBSensor
from src.sensor.noise_profile import (
    FunctionProfile,
    PoissonGaussianProfile,
    TabulatedProfile,
    load_noise_profile,
)
from src.camera import AutoExposure, AutoWhiteBalance

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CANON_R6 = os.path.join(ROOT, "datasets", "sensors", "canon_r6.json")
LENS = os.path.join(ROOT, "datasets", "lenses", "camera", "rf50mm_f1.8.json")


# ===========================
# Base Sensor tests
# ===========================

class TestSensorInit:
    """Test Sensor initialization."""

    def test_sensor_init_default(self, device_auto):
        """Should initialize with default parameters."""
        sensor = Sensor()
        assert sensor.size == (8.0, 6.0)
        assert sensor.res == (4000, 3000)

    def test_sensor_init_custom(self, device_auto):
        """Should initialize with custom parameters."""
        sensor = Sensor(size=(10.0, 8.0), res=(5000, 4000))
        assert sensor.size == (10.0, 8.0)
        assert sensor.res == (5000, 4000)

    def test_sensor_to_device(self, device_auto):
        """Should move to device."""
        sensor = Sensor()
        sensor.to(device_auto)
        assert sensor.device.type == device_auto.type


class TestSensorResponseCurve:
    """Test sensor response curve."""

    def test_response_curve_linear(self, device_auto):
        """Default response curve should be identity."""
        sensor = Sensor()

        img_irr = torch.rand(1, 3, 64, 64, device=device_auto)
        img_raw = sensor.response_curve(img_irr)
        assert torch.allclose(img_irr, img_raw)


class TestSensorIdeal:
    """The base Sensor's defaults are ideal: no noise, no ADC, raw in [0, 1]."""

    def test_ideal_capture(self, device_auto):
        """Raw is the normalized signal clipped to [0, 1], the same every time."""
        sensor = Sensor()
        signal = torch.rand(1, 3, 16, 16, device=device_auto) * 1.5 - 0.25
        raw = sensor.capture_normalized(signal, 100)
        assert torch.equal(raw, signal.clamp(0, 1))
        assert torch.equal(sensor.capture_normalized(signal, 100), raw)


# ===========================
# MonoSensor tests
# ===========================

class TestMonoSensorInit:
    """Test MonoSensor initialization."""

    def test_mono_sensor_init_default(self, device_auto):
        """Should initialize with default parameters."""
        sensor = MonoSensor()
        assert sensor.bit == 10
        assert sensor.black_level == 64
        assert sensor.nbit_max == 2**10 - 1

    def test_mono_sensor_init_custom(self, device_auto):
        """Should initialize with custom parameters."""
        sensor = MonoSensor(
            bit=12,
            black_level=256,
            size=(8.0, 6.0),
            res=(4000, 3000),
            full_well=20000,
            read_noise_pre_gain=2.0,
        )
        assert sensor.bit == 12
        assert sensor.black_level == 256
        assert sensor.nbit_max == 2**12 - 1
        assert (sensor.full_well, sensor.read_noise_pre_gain) == (20000, 2.0)


class TestMonoSensorNoise:
    """MonoSensor capture: one channel, whole DN in range, noisier at high ISO."""

    def test_shape_and_device(self, device_auto):
        """RGB input gives one channel; each sample can have its own ISO."""
        sensor = MonoSensor().to(device_auto)
        signal = torch.rand(4, 3, 64, 64, device=device_auto) * 0.5
        iso = torch.tensor([100.0, 200.0, 400.0, 800.0], device=device_auto)
        raw = sensor.capture_normalized(signal, iso)
        assert raw.shape == (4, 1, 64, 64)
        assert raw.device.type == device_auto.type

    def test_quantized_and_clipped(self, device_auto):
        """Output is whole DN within [0, 2**bit - 1], also when overexposed."""
        sensor = MonoSensor(bit=10).to(device_auto)
        signal = torch.rand(1, 3, 64, 64, device=device_auto) * 1.5
        raw = sensor.capture_normalized(signal, 800)
        assert torch.equal(raw, raw.round())
        assert raw.min() >= 0 and raw.max() <= sensor.nbit_max

    def test_noise_grows_with_iso(self, device_auto):
        """At the same output level, higher ISO means fewer electrons and more noise."""
        sensor = MonoSensor().to(device_auto)
        signal = torch.full((2, 1, 128, 128), 0.3, device=device_auto)
        torch.manual_seed(0)
        raw = sensor.capture_normalized(signal, torch.tensor([100.0, 800.0], device=device_auto))
        std = raw.std(dim=(1, 2, 3))
        assert std[1] > 2 * std[0] > 0


class TestMonoSensorResponseCurve:
    """Test MonoSensor spectral response curve."""

    def test_response_curve_no_spectral(self, device_auto):
        """Without spectral response, single-channel input passes through."""
        sensor = MonoSensor()
        sensor.to(device_auto)

        img = torch.rand(1, 1, 64, 64, device=device_auto)
        img_raw = sensor.response_curve(img)
        assert torch.allclose(img_raw, img)

    def test_response_curve_multichannel_fallback(self, device_auto):
        """Without spectral response, multi-channel input is averaged."""
        sensor = MonoSensor()
        sensor.to(device_auto)

        img = torch.rand(1, 3, 64, 64, device=device_auto)
        img_raw = sensor.response_curve(img)
        assert img_raw.shape == (1, 1, 64, 64)
        assert torch.allclose(img_raw, img.mean(dim=1, keepdim=True))

    def test_response_curve_spectral(self, device_auto):
        """With spectral response, should weight and sum spectral channels."""
        wavelengths = [400, 500, 600]
        spectral_response = [0.2, 0.6, 0.2]
        sensor = MonoSensor(wavelengths=wavelengths, spectral_response=spectral_response)
        sensor.to(device_auto)

        img = torch.ones(1, 3, 64, 64, device=device_auto)
        img_raw = sensor.response_curve(img)
        assert img_raw.shape == (1, 1, 64, 64)
        # Normalized response sums to 1, so uniform input -> 1.0
        assert torch.allclose(img_raw, torch.ones_like(img_raw), atol=1e-5)

    def test_response_curve_spectral_shape(self, device_auto):
        """Spectral response should reduce N wavelength channels to 1."""
        wavelengths = [400, 450, 500, 550, 600]
        spectral_response = [0.1, 0.3, 0.5, 0.3, 0.1]
        sensor = MonoSensor(wavelengths=wavelengths, spectral_response=spectral_response)
        sensor.to(device_auto)

        img = torch.rand(2, 5, 32, 32, device=device_auto)
        img_raw = sensor.response_curve(img)
        assert img_raw.shape == (2, 1, 32, 32)

    def test_response_curve_spectral_weighting(self, device_auto):
        """Spectral response should apply correct weights."""
        wavelengths = [400, 500, 600]
        spectral_response = [1.0, 0.0, 0.0]  # only responds to first channel
        sensor = MonoSensor(wavelengths=wavelengths, spectral_response=spectral_response)
        sensor.to(device_auto)

        img = torch.zeros(1, 3, 8, 8, device=device_auto)
        img[:, 0] = 0.5  # only first channel has signal
        img[:, 1] = 0.8
        img[:, 2] = 0.3

        img_raw = sensor.response_curve(img)
        # Should only see channel 0 contribution
        assert torch.allclose(img_raw, torch.full_like(img_raw, 0.5), atol=1e-5)


# ===========================
# Physical capture and auto exposure
# ===========================

class TestExposure:
    """Test the sensor's lux -> DN capture."""

    def test_lux_to_mean_dn(self, device_auto):
        """18% gray at 100 lux, f/2.8, 1/60 s, ISO 100 gives the ISO 12232 mean DN."""
        sensor = RGBSensor.from_config(CANON_R6).to(device_auto)
        luminance = 0.18 * 100 / math.pi
        irradiance = luminance * math.pi * 0.9 / (4 * 2.8**2)  # lens throughput, T = 0.9
        img = torch.full((1, 3, 64, 64), irradiance, device=device_auto)
        bayer = sensor.capture(img, 1 / 60, 100, noise=False)

        # H = E * t lux*s, raw = H * ISO / 78 = 0.01104
        raw_expected = irradiance / 60 * 100 / 78
        dn_expected = 2048 + (2**14 - 1 - 2048) * raw_expected  # ~2206
        assert bayer.mean().item() == pytest.approx(dn_expected, abs=1.0)

    def test_saturation(self, device_auto):
        """Overexposure clips at full scale."""
        sensor = RGBSensor.from_config(CANON_R6).to(device_auto)
        img = torch.full((1, 3, 8, 8), 1e5, device=device_auto)
        assert sensor.capture(img, 1 / 60, 100).max().item() == sensor.nbit_max

    def test_high_iso_allowed(self, device_auto):
        """Capture accepts ISO above 800."""
        sensor = RGBSensor().to(device_auto)
        signal = torch.rand(1, 3, 16, 16, device=device_auto) * 0.1
        raw = sensor.capture_normalized(signal, torch.tensor([6400.0], device=device_auto))
        assert raw.shape == (1, 1, 16, 16)


class TestSensorInterface:
    """The sensor members Camera uses besides capture: raw_format and capture_normalized."""

    def test_raw_format(self):
        """Each sensor reports its black level, white level, and Bayer pattern."""
        rgb = RGBSensor.from_config(CANON_R6)
        assert rgb.raw_format == RawFormat(rgb.black_level, 2**rgb.bit - 1, rgb.bayer_pattern)
        assert MonoSensor(bit=12, black_level=200).raw_format == RawFormat(200, 4095, None)
        assert Sensor().raw_format == RawFormat(0.0, 1.0, None)

    def test_raw_format_follows_attributes(self):
        """The format is read from the sensor's current settings."""
        sensor = RGBSensor(bit=12, black_level=256, bayer_pattern="bggr")
        sensor.black_level = 128
        assert sensor.raw_format == RawFormat(128, 4095, "bggr")

    def test_capture_normalized_full_scale(self, device_auto):
        """Without noise, 0 maps to the black level and 1 to the white level."""
        sensor = RGBSensor.from_config(CANON_R6).to(device_auto)
        fmt = sensor.raw_format
        signal = torch.zeros(1, 3, 4, 4, device=device_auto)
        signal[..., 0::2, :] = 1.0
        raw = sensor.capture_normalized(signal, 100, noise=False)
        assert raw.shape == (1, 1, 4, 4)
        assert raw[..., 0::2, :].unique().tolist() == [fmt.white_level]
        assert raw[..., 1::2, :].unique().tolist() == [fmt.black_level]

    def test_capture_normalized_noise(self, device_auto):
        """Noise is added to the clean raw image in whole DN, and grows with ISO."""
        # Explicit noise, so the test does not depend on the values in canon_r6.json
        sensor = RGBSensor(bit=14, black_level=2048, full_well=50000.0, read_noise_pre_gain=2.0)
        sensor.to(device_auto)
        signal = torch.full((1, 3, 32, 32), 0.2, device=device_auto)
        clean = sensor.capture_normalized(signal, 100, noise=False)
        torch.manual_seed(0)
        low = sensor.capture_normalized(signal, 100)
        torch.manual_seed(0)
        high = sensor.capture_normalized(signal, 3200)
        assert torch.equal(low, torch.round(low))
        assert (high - clean).std() > (low - clean).std() > 0


class TestGainChain:
    """Photon transfer checks of the pixel model: shot noise, read noise, analog and digital gain."""

    BL, FULL_WELL, PRE, POST = 2048, 50000.0, 2.0, 4.0  # analog gain up to 16, ISO 1600

    @pytest.fixture
    def sensor(self, device_auto):
        return RGBSensor(
            bit=14,
            black_level=self.BL,
            full_well=self.FULL_WELL,
            read_noise_pre_gain=self.PRE,
            read_noise_post_gain=self.POST,
            analog_gain_max=16,
        ).to(device_auto)

    @staticmethod
    def flat(sensor, level, iso, n=256, noise=True):
        """Raw above the black level [DN] for a flat field at ``level`` of full scale."""
        signal = torch.full((1, 3, n, n), float(level), device=sensor.device)
        return sensor.capture_normalized(signal, iso, noise=noise) - sensor.black_level

    def system_gain(self, sensor):
        """K [DN/e-] at unity gain: the full well fills the ADC."""
        return (sensor.nbit_max - self.BL) / self.FULL_WELL

    @pytest.mark.parametrize("iso", [100, 800, 6400])
    def test_shot_noise_slope(self, sensor, iso):
        """Variance grows with the mean at K * total gain, whether the gain is analog or digital."""
        torch.manual_seed(0)
        low, high = self.flat(sensor, 0.05, iso), self.flat(sensor, 0.5, iso)
        slope = ((high.var() - low.var()) / (high.mean() - low.mean())).item()
        assert slope == pytest.approx(self.system_gain(sensor) * iso / 100, rel=0.05)

    @pytest.mark.parametrize("iso", [100, 1600, 6400])
    def test_read_noise(self, sensor, iso):
        """Dark variance is (K g_a g_d pre)^2 + g_d^2 (post^2 + 1/12): analog gain does not amplify post."""
        torch.manual_seed(0)
        g_a = min(iso / 100, 16)
        g_d = iso / 100 / g_a
        expected = (self.system_gain(sensor) * g_a * g_d * self.PRE) ** 2 + g_d**2 * (self.POST**2 + 1 / 12)
        assert self.flat(sensor, 0.0, iso).var().item() == pytest.approx(expected, rel=0.03)

    def test_digital_gain_levels(self, sensor):
        """Above the analog maximum, output levels are g_d DN apart; below it, 1 DN."""
        torch.manual_seed(0)
        assert torch.all(self.flat(sensor, 0.2, 6400) % 4 == 0)  # g_d = 4
        assert torch.any(self.flat(sensor, 0.2, 1600) % 4 != 0)  # g_d = 1

    def test_electrons_do_not_depend_on_iso(self, sensor):
        """At a fixed exposure, the electron count is the same at every ISO, also below base."""
        H = 0.5 * 78 / 6400  # about half scale at ISO 6400 [lux*s]
        torch.manual_seed(0)
        irradiance = (H * (0.5 + torch.rand(1, 1, 64, 64, device=sensor.device))).repeat(1, 3, 1, 1)
        expected = irradiance.mean().item() * sensor.electrons_per_lux_s
        for iso in [50, 100, 400, 1600, 6400]:
            raw = sensor.capture(irradiance, 1.0, iso, noise=False) - self.BL
            electrons = raw.mean().item() / (self.system_gain(sensor) * iso / 100)
            assert electrons == pytest.approx(expected, rel=0.01)

    def test_saturation_is_flat_above_base(self, sensor):
        """From twice base ISO, the ADC clips first: saturated pixels read exactly the white level."""
        torch.manual_seed(0)
        raw = self.flat(sensor, 8.0, 400) + self.BL
        assert torch.all(raw == sensor.nbit_max)

    def test_iso_below_base(self, sensor):
        """Below base ISO, digital gain under 1 lowers the raw white point."""
        raw = self.flat(sensor, 8.0, 50, noise=False) + self.BL
        expected = torch.round(torch.tensor(self.BL + 0.5 * (sensor.nbit_max - self.BL)))
        assert torch.all(raw == expected.item())

    def test_gradient(self, sensor):
        """Quantization and shot noise pass gradients straight through, with and without noise."""
        iso = 400
        for noise in (True, False):
            irradiance = torch.full((1, 3, 16, 16), 0.2 * 78 / iso, device=sensor.device, requires_grad=True)
            sensor.capture(irradiance, 1.0, iso, noise=noise).sum().backward()
            # One color per pixel; d raw / d illuminance = exposure gain * full scale
            expected = 16 * 16 * iso / 78 * (sensor.nbit_max - self.BL)
            assert irradiance.grad.sum().item() == pytest.approx(expected, rel=1e-4)

    def test_no_full_well_is_noise_free(self, device_auto):
        """Without a full well there is no shot noise, so capture is deterministic."""
        sensor = RGBSensor(bit=14, black_level=2048, full_well=None, read_noise_pre_gain=0.0).to(device_auto)
        signal = torch.rand(1, 3, 32, 32, device=device_auto)
        noisy = sensor.capture_normalized(signal, 800)
        assert torch.equal(noisy, sensor.capture_normalized(signal, 800, noise=False))

    def test_pre_gain_read_noise_needs_full_well(self, sensor):
        """Read noise in electrons needs a full well, at construction and at capture."""
        with pytest.raises(ValueError, match="full_well"):
            RGBSensor(full_well=None, read_noise_pre_gain=1.0)
        sensor.full_well = None
        with pytest.raises(ValueError, match="full_well"):
            self.flat(sensor, 0.1, 100)


class TestQuantumEfficiency:
    """Electrons from quantum efficiency and pixel area; the base ISO is derived from them."""

    @staticmethod
    def make(res=(5472, 3648), **kwargs):
        return RGBSensor(
            size=(36.0, 24.0),
            res=res,
            bit=14,
            black_level=2048,
            quantum_efficiency=0.4,
            full_well=50000.0,
            read_noise_pre_gain=0.0,
            **kwargs,
        )

    def test_photons_per_lux(self):
        """1 lux of 555 nm light is about 4090 photons per s per um^2."""
        assert PHOTONS_PER_LUX_S_UM2 == pytest.approx(4090, rel=1e-3)

    def test_electrons_from_qe(self):
        sensor = self.make(exposure_calib=0.8)
        pixel_area = (36.0 / 5472 * 1e3) ** 2  # um^2
        assert sensor.electrons_per_lux_s == pytest.approx(0.4 * pixel_area * PHOTONS_PER_LUX_S_UM2)

    def test_auto_exposure_and_electrons_agree(self):
        """AE hits its target, and the raw holds QE * area * photons electrons, with exposure_calib != 1."""
        sensor = self.make(exposure_calib=0.8)
        irradiance = torch.full((1, 3, 32, 32), 0.5)  # lux, dim: AE raises ISO above base
        ae = AutoExposure()
        t, iso = ae(irradiance, sensor.exposure_gain(1.0, 1.0))
        assert iso.item() > sensor.iso_base
        raw = sensor.capture(irradiance, t, iso, noise=False) - 2048
        full_scale = sensor.nbit_max - 2048
        assert (raw.mean() / full_scale).item() == pytest.approx(ae.target, rel=1e-3)
        electrons = raw.mean() / (full_scale / 50000.0 * iso / sensor.iso_base)
        assert electrons.item() == pytest.approx(0.5 * t.item() * sensor.electrons_per_lux_s, rel=1e-3)

    def test_pixel_pitch(self):
        """Halving the pixel pitch quarters the electrons at the same exposure."""
        big, small = self.make(), self.make(res=(10944, 7296))
        assert big.electrons_per_lux_s / small.electrons_per_lux_s == pytest.approx(4.0)

    def test_inconsistent_parameters(self):
        with pytest.raises(ValueError, match="not both"):
            self.make(iso_base=100)
        with pytest.raises(ValueError, match="full_well"):
            RGBSensor(quantum_efficiency=0.4, full_well=None, read_noise_pre_gain=0.0)


class TestNoiseConfig:
    """Gain and noise keys in sensor JSON files, including the older DN-domain keys."""

    @staticmethod
    def write(tmp_path, **keys):
        config = {"sensor_size": [36, 24], "sensor_res": [5472, 3648], "bit": 14, "black_level": 2048, **keys}
        path = tmp_path / "sensor.json"
        path.write_text(json.dumps(config))
        return path

    def test_keys(self, tmp_path):
        path = self.write(
            tmp_path,
            iso_base=200,
            full_well=40000,
            read_noise_pre_gain=1.5,
            read_noise_post_gain=2.0,
            analog_gain_max=32,
        )
        s = RGBSensor.from_config(path)
        params = (s.iso_base, s.full_well, s.read_noise_pre_gain, s.read_noise_post_gain, s.analog_gain_max)
        assert params == (200, 40000, 1.5, 2.0, 32)

    def test_missing_keys_are_off(self, tmp_path):
        """A config only gets the noise it states: missing read noise is zero, no full well means no shot noise."""
        s = RGBSensor.from_config(self.write(tmp_path, full_well=40000))
        assert (s.full_well, s.read_noise_pre_gain, s.read_noise_post_gain) == (40000, 0.0, 0.0)
        s = RGBSensor.from_config(self.write(tmp_path))
        assert s.full_well is None and s.read_noise_pre_gain == 0.0

    def test_legacy_keys(self, tmp_path):
        """alpha^2 is the system gain [DN/e-]; the old model's read noise was read_noise_std * ISO / iso_base."""
        path = self.write(tmp_path, read_noise_std=2.0, shot_noise_std_alpha=0.5, shot_noise_std_beta=0.0)
        s = RGBSensor.from_config(path)
        assert s.full_well == pytest.approx(14335 / 0.25)
        assert s.read_noise_pre_gain == pytest.approx(8.0)
        assert s.read_noise_post_gain == 0.0
        torch.manual_seed(0)
        dark = s.capture_normalized(torch.zeros(1, 3, 256, 256), 400) - 2048
        assert dark.std().item() == pytest.approx(2.0 * 4, rel=0.03)

    def test_legacy_noise_free(self, tmp_path):
        s = RGBSensor.from_config(self.write(tmp_path, read_noise_std=0.0, shot_noise_std_alpha=0.0))
        assert s.full_well is None and s.read_noise_pre_gain == 0.0

    def test_legacy_beta_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="beta.*noise_profile"):
            RGBSensor.from_config(self.write(tmp_path, shot_noise_std_alpha=0.5, shot_noise_std_beta=0.1))

    def test_canon_r6_noise(self):
        """canon_r6.json has assumed typical full-frame noise values, labelled as such."""
        with open(CANON_R6) as f:
            config = json.load(f)
        assert "assumed" in config["noise_link"]
        sensor = RGBSensor.from_config(CANON_R6)
        assert (sensor.full_well, sensor.read_noise_pre_gain) == (50000, 1.5)
        assert (sensor.read_noise_post_gain, sensor.analog_gain_max) == (3.0, 64)
        k = (sensor.white_level - sensor.black_level) / sensor.full_well
        assert k == pytest.approx(0.2867, abs=1e-4)
        signal = torch.rand(1, 3, 16, 16)
        torch.manual_seed(0)
        noisy = sensor.capture_normalized(signal, 3200)
        assert not torch.equal(noisy, sensor.capture_normalized(signal, 3200, noise=False))


class TestNoiseProfile:
    """Calibrated noise statistics in place of the pixel model. All profile values are illustrative."""

    BL = 2048
    FS = 2**14 - 1 - BL  # full scale [DN]
    # var = a * S + b at the analog ISOs 100 and 400
    ISO, A, B = [100, 400], [0.5, 2.0], [16.0, 40.0]

    def profile(self, **kwargs):
        return PoissonGaussianProfile(iso=self.ISO, a=self.A, b=self.B, **kwargs)

    def table(self):
        """The same noise as ``profile``, as measured std at signal levels."""
        levels = [0.0, 1000.0, 4000.0, float(self.FS)]
        std = [[math.sqrt(a * s + b) for s in levels] for a, b in zip(self.A, self.B)]
        return TabulatedProfile(iso=self.ISO, signal=levels, std=std)

    def sensor(self, profile, device, analog_gain_max=None):
        return RGBSensor(bit=14, black_level=self.BL, noise_profile=profile, analog_gain_max=analog_gain_max).to(
            device
        )

    def flat(self, sensor, level, iso, n=256):
        """Raw above the black level [DN] for a flat field at ``level`` of full scale."""
        signal = torch.full((1, 3, n, n), float(level), device=sensor.device)
        return sensor.capture_normalized(signal, iso) - self.BL

    # (ISO, digital gain, a, b) of the output with analog gain up to 4 (ISO 400): analog ISOs as
    # calibrated and interpolated; ISO 1600 is ISO 400 times digital gain 4, so a -> 4 a and b -> 16 b;
    # ISO 50 is ISO 100 times digital gain 0.5.
    CASES = [(100, 1, 0.5, 16.0), (400, 1, 2.0, 40.0), (200, 1, 1.0, 24.0), (1600, 4, 8.0, 640.0), (50, 0.5, 0.25, 4.0)]

    @pytest.mark.parametrize("form", ["poisson", "gaussian", "table"])
    @pytest.mark.parametrize("iso, g_d, a, b", CASES)
    def test_variance(self, device_auto, form, iso, g_d, a, b):
        """The raw variance is a * S + b, plus the ADC rounding scaled by the digital gain, in every form."""
        profile = self.table() if form == "table" else self.profile(sampling=form)
        sensor = self.sensor(profile, device_auto, analog_gain_max=4)
        torch.manual_seed(0)
        raw = self.flat(sensor, 0.15, iso)
        signal = 0.15 * self.FS
        assert raw.mean().item() == pytest.approx(signal, abs=0.5 * g_d)
        assert raw.var().item() == pytest.approx(a * signal + b + g_d**2 / 12, rel=0.03)

    def test_digital_gain_levels(self, device_auto):
        """Digital gain scales the digital numbers after the ADC: output levels are g_d DN apart."""
        sensor = self.sensor(self.profile(), device_auto, analog_gain_max=4)
        torch.manual_seed(0)
        assert torch.all(self.flat(sensor, 0.15, 1600) % 4 == 0)  # digital gain 4
        assert not torch.all(self.flat(sensor, 0.15, 400) % 4 == 0)  # analog gain 4

    def test_uncalibrated_analog_iso(self, device_auto):
        """An analog ISO outside the calibration raises: the profile cannot tell how analog gain scales it."""
        sensor = self.sensor(self.profile(), device_auto)  # analog gain unlimited
        with pytest.raises(ValueError, match=r"Analog ISO \[800.0\] is outside .*\[100, 400\].*analog_gain_max"):
            self.flat(sensor, 0.15, 800)
        with pytest.raises(ValueError, match="outside"):
            self.profile().variance(torch.ones(1, 1, 2, 2), torch.tensor([90.0]))

    def test_calibrated_isos_are_analog(self):
        """The calibrated ISOs run from the base ISO to the top of the analog range."""
        assert RGBSensor(noise_profile=self.profile(), analog_gain_max=4).analog_gain_max == 4
        assert RGBSensor(noise_profile=PoissonGaussianProfile(iso=[200, 800], a=[1, 4], b=[1, 1])).iso_base == 200
        with pytest.raises(ValueError, match="includes digital gain"):
            RGBSensor(noise_profile=self.profile(), analog_gain_max=2)
        with pytest.raises(ValueError, match="not calibrated"):
            RGBSensor(noise_profile=self.profile(), analog_gain_max=8)
        with pytest.raises(ValueError, match="base ISO"):
            RGBSensor(noise_profile=self.profile(), iso_base=200)

    def test_table_interpolates_variance(self):
        """Between levels the table interpolates the variance, exact for Poisson-Gaussian noise."""
        signal = torch.tensor([0.0, 500.0, 2500.0, 9000.0, 30000.0]).reshape(1, 1, 1, 5)
        iso = torch.tensor([300.0])
        expected = self.profile().variance(signal.clamp(max=self.FS), iso)
        assert torch.allclose(self.table().variance(signal, iso), expected, rtol=1e-5)

    def test_poisson_at_low_counts(self, device_auto):
        """With b = 0 the noise is a * Poisson(S / a): whole multiples of a, mean and variance S / a."""
        sensor = self.sensor(PoissonGaussianProfile(iso=[100], a=[4.0], b=[0.0]), device_auto)
        torch.manual_seed(0)
        raw = self.flat(sensor, 2 * 4.0 / self.FS, 100)  # 2 electrons
        assert torch.all(raw % 4 == 0)
        electrons = raw / 4
        assert electrons.mean().item() == pytest.approx(2.0, rel=0.02)
        assert electrons.var().item() == pytest.approx(2.0, rel=0.03)
        assert (electrons == 0).float().mean().item() == pytest.approx(math.exp(-2), rel=0.05)

    def test_function(self, device_auto):
        """A fitted function gives the std directly, here linear in the signal."""
        sensor = self.sensor(lambda s, iso: 0.01 * s + 3.0 * iso / 100, device_auto)
        assert isinstance(sensor.noise_profile, FunctionProfile)
        torch.manual_seed(0)
        for level, iso in [(0.0, 400), (0.5, 100)]:
            raw = self.flat(sensor, level, iso)
            std = 0.01 * level * self.FS + 3.0 * iso / 100
            assert raw.std().item() == pytest.approx(std, rel=0.03)

    def test_function_gets_analog_iso(self, device_auto):
        """A function sees the analog ISO; the sensor applies the digital gain after it."""
        seen = []

        def std(signal, iso):
            seen.append(iso.flatten().tolist())
            return torch.full_like(signal, 5.0)

        sensor = self.sensor(std, device_auto, analog_gain_max=4)
        torch.manual_seed(0)
        raw = self.flat(sensor, 0.15, 1600)
        assert seen == [[400.0]]
        assert raw.std().item() == pytest.approx(4 * math.sqrt(25 + 1 / 12), rel=0.03)

    def test_noise_off_and_saturation(self, device_auto):
        """noise=False is the pixel model's clean readout; saturation and white point follow the gains."""
        sensor = self.sensor(self.profile(), device_auto)
        ideal = RGBSensor(bit=14, black_level=self.BL, full_well=None, read_noise_pre_gain=0.0).to(device_auto)
        signal = torch.rand(2, 3, 16, 16, device=device_auto) * 1.2
        for iso in (50, 400):
            assert torch.equal(
                sensor.capture_normalized(signal, iso, noise=False), ideal.capture_normalized(signal, iso, noise=False)
            )
        torch.manual_seed(0)
        assert torch.all(self.flat(sensor, 1.5, 400) == self.FS)  # analog gain 4: the ADC clips
        assert self.flat(sensor, 1.5, 50).max().item() == round(0.5 * self.FS)  # ISO 50: digital gain 0.5

    def test_gradient(self, device_auto):
        """Profile noise passes the gradient straight through, like the pixel model, with analog and digital gain."""
        for sampling, iso in [("poisson", 400), ("gaussian", 400), ("poisson", 1600)]:
            sensor = self.sensor(self.profile(sampling=sampling), device_auto, analog_gain_max=4)
            signal = torch.full((1, 3, 16, 16), 0.2, device=device_auto, requires_grad=True)
            sensor.capture_normalized(signal, iso).sum().backward()
            assert signal.grad.sum().item() == pytest.approx(16 * 16 * self.FS, rel=1e-4)

    def test_mono_sensor(self, device_auto):
        sensor = MonoSensor(bit=14, black_level=self.BL, noise_profile=self.profile()).to(device_auto)
        torch.manual_seed(0)
        raw = self.flat(sensor, 0.15, 100)
        assert raw.var().item() == pytest.approx(0.5 * 0.15 * self.FS + 16 + 1 / 12, rel=0.03)

    def test_replaces_pixel_model(self):
        """A profile drops the subclass's default noise and conflicts with given pixel noise parameters."""
        sensor = RGBSensor(noise_profile=self.profile())
        assert sensor.full_well is None and sensor.read_noise_pre_gain == 0.0
        assert RGBSensor().full_well == 6000.0  # default without a profile
        for key, value in [("full_well", 6000.0), ("read_noise_pre_gain", 3.0), ("read_noise_post_gain", 1.0)]:
            with pytest.raises(ValueError, match="noise_profile"):
                RGBSensor(noise_profile=self.profile(), **{key: value})

    def test_checks(self):
        with pytest.raises(ValueError, match="increasing"):
            PoissonGaussianProfile(iso=[400, 100], a=[1, 1], b=[1, 1])
        with pytest.raises(ValueError, match="one value per ISO"):
            PoissonGaussianProfile(iso=[100, 400], a=[1], b=[1, 1])
        with pytest.raises(ValueError, match="gaussian"):
            PoissonGaussianProfile(iso=[100], a=[1], b=[-2.0])
        with pytest.raises(ValueError, match="one row per ISO"):
            TabulatedProfile(iso=[100, 400], signal=[0, 100], std=[[1, 2]])
        with pytest.raises(TypeError):
            FunctionProfile(3.0)

    def test_negative_offset(self, device_auto):
        """A fit with b < 0 works with Gaussian sampling, which clamps the variance at zero."""
        sensor = self.sensor(PoissonGaussianProfile(iso=[100], a=[1.0], b=[-50.0], sampling="gaussian"), device_auto)
        torch.manual_seed(0)
        assert torch.equal(self.flat(sensor, 0.0, 100), torch.zeros(1, 1, 256, 256, device=device_auto))
        raw = self.flat(sensor, 0.15, 100)
        assert raw.var().item() == pytest.approx(0.15 * self.FS - 50 + 1 / 12, rel=0.03)

    def test_normalized_units(self):
        """Normalized (DNG) units: var_DN = full_scale * a_n * S + full_scale^2 * b_n."""
        a_n, b_n = [0.5 / self.FS, 2.0 / self.FS], [16.0 / self.FS**2, 40.0 / self.FS**2]
        normalized = load_noise_profile(
            {"model": "poisson_gaussian", "units": "normalized", "iso": self.ISO, "a": a_n, "b": b_n}, self.FS
        )
        signal = torch.tensor([0.0, 100.0, 5000.0]).reshape(1, 1, 1, 3)
        iso = torch.tensor([250.0])
        assert torch.allclose(normalized.variance(signal, iso), self.profile().variance(signal, iso))
        levels = [0.0, 0.5, 1.0]
        table = load_noise_profile(
            {"model": "table", "units": "normalized", "iso": [100], "signal": levels, "std": [[0.001, 0.002, 0.004]]},
            self.FS,
        )
        assert table.signal == [v * self.FS for v in levels]
        assert table.std == [[v * self.FS for v in (0.001, 0.002, 0.004)]]

    def test_config(self, tmp_path):
        config = {
            "sensor_size": [36, 24],
            "sensor_res": [5472, 3648],
            "bit": 14,
            "black_level": self.BL,
            "analog_gain_max": 4,
            "noise_profile": {"model": "poisson_gaussian", "iso": self.ISO, "a": self.A, "b": self.B},
        }
        path = tmp_path / "sensor.json"
        path.write_text(json.dumps(config))
        sensor = RGBSensor.from_config(path)
        assert isinstance(sensor.noise_profile, PoissonGaussianProfile)
        assert (sensor.noise_profile.a, sensor.noise_profile.b) == (self.A, self.B)
        assert (sensor.full_well, sensor.iso_base, sensor.analog_gain_max) == (None, 100, 4)
        assert MonoSensor.from_config(path).noise_profile.iso == [100.0, 400.0]
        assert Sensor.from_config(path).noise_profile is None  # "simple" stays ideal

        config["noise_profile"] = {"model": "table", "iso": [100, 400], "signal": [0, 100], "std": [[2, 4], [3, 6]]}
        path.write_text(json.dumps(config))
        assert isinstance(RGBSensor.from_config(path).noise_profile, TabulatedProfile)

        for extra in ({"full_well": 40000}, {"read_noise_std": 2.0}):
            path.write_text(json.dumps({**config, **extra}))
            with pytest.raises(ValueError, match="noise_profile"):
                RGBSensor.from_config(path)
        config["noise_profile"] = {"model": "cubic", "iso": [100]}
        path.write_text(json.dumps(config))
        with pytest.raises(ValueError, match="model"):
            RGBSensor.from_config(path)


SAMPLINGS = ("poisson", "gaussian")


class TestAutoExposure:
    """Test the AE controller modes."""

    GAIN = 1 / 78  # saturation-based ISO: normalized raw per lux*s at ISO 1

    @staticmethod
    def uniform(lux):
        return torch.ones(len(lux), 3, 4, 4) * torch.tensor(lux).view(-1, 1, 1, 1)

    def hits_target(self, ae, irradiance, t, iso):
        raw = irradiance[:, 1].mean(dim=(-2, -1)) * t * iso * self.GAIN
        return torch.allclose(raw, torch.full_like(raw, ae.target), rtol=1e-5)

    def test_program_mode(self):
        """Bright: short t at base ISO. Dim: t at the handheld limit, ISO rises. Very dim: ISO capped."""
        ae = AutoExposure()
        irradiance = self.uniform([100.0, 1.0, 1e-3])
        t, iso = ae(irradiance, self.GAIN)
        assert iso[0].item() == 100 and t[0].item() < 1 / 30
        assert t[1].item() == pytest.approx(1 / 30) and iso[1].item() > 100
        assert iso[2].item() == 25600  # underexposed
        assert self.hits_target(ae, irradiance[:2], t[:2], iso[:2])

    def test_priority_modes(self):
        """ISO priority picks t; shutter priority picks ISO."""
        ae = AutoExposure()
        irradiance = self.uniform([10.0])
        t, iso = ae(irradiance, self.GAIN, iso=400.0)
        assert iso == 400.0 and self.hits_target(ae, irradiance, t, iso)
        t, iso = ae(irradiance, self.GAIN, exposure_time=0.001)
        assert t == 0.001 and self.hits_target(ae, irradiance, t, iso)

    def test_manual_passthrough(self):
        """Both settings given: returned unchanged."""
        t, iso = AutoExposure()(self.uniform([10.0]), self.GAIN, exposure_time=0.01, iso=800.0)
        assert (t, iso) == (0.01, 800.0)


class TestAutoWhiteBalance:
    """Test the AWB controller: it returns gains and never changes pixels."""

    def test_gray_world_rgb(self):
        """Gray world equalizes the channel means, with the green gain fixed at 1."""
        rgb = torch.ones(2, 3, 4, 4) * torch.tensor([0.25, 0.5, 0.2]).view(1, 3, 1, 1)
        awb = AutoWhiteBalance(method="gray_world")
        gains = awb(rgb)
        assert gains.shape == (2, 3)
        assert torch.allclose(gains, torch.tensor([[2.0, 1.0, 2.5]]).expand(2, 3), atol=1e-4)
        assert torch.equal(awb.last_gains, gains)

    def test_gray_world_bayer_bggr(self):
        """Gray world on a BGGR mosaic averages each color's samples."""
        bayer = torch.zeros(1, 1, 4, 4)
        bayer[..., 0::2, 0::2] = 0.2  # B
        bayer[..., 0::2, 1::2] = 0.5  # G
        bayer[..., 1::2, 0::2] = 0.5  # G
        bayer[..., 1::2, 1::2] = 0.25  # R
        gains = AutoWhiteBalance(method="gray_world", bayer_pattern="bggr")(bayer)
        assert torch.allclose(gains, torch.tensor([[2.0, 1.0, 2.5]]), atol=1e-4)

    def test_manual(self):
        """Manual mode returns the given gains for every sample, and needs gains."""
        awb = AutoWhiteBalance(method="manual")
        gains = awb(torch.zeros(3, 3, 2, 2), gains=torch.tensor([1.85, 1.0, 1.64]))
        assert gains.shape == (3, 3)
        assert torch.allclose(gains[2], torch.tensor([1.85, 1.0, 1.64]))
        with pytest.raises(ValueError):
            awb(torch.zeros(1, 3, 2, 2))

    def test_unknown_method(self):
        """An unknown method fails at construction."""
        with pytest.raises(ValueError):
            AutoWhiteBalance(method="naive")


@pytest.fixture(scope="module")
def camera():
    from src.camera import Camera

    return Camera(
        lens_file=os.path.join(ROOT, "datasets", "lenses", "camera", "rf50mm_f1.8.json"),
        sensor_file=CANON_R6,
        device="cpu",
    )


class TestCameraExposure:
    """Test physical capture through Camera.render."""

    def test_manual_exposure(self, camera):
        """Manual exposure with fnum override: GT green equals the predicted raw level."""
        gray = torch.full((1, 3, 64, 64), 0.18 ** (1 / 2.2))  # sRGB 18% gray
        data = {
            "img": gray,
            "iso": torch.tensor([100.0]),
            "field_center": torch.tensor([[0.0, 0.0]]),
            "lux": torch.tensor([100.0]),
            "exposure_time": torch.tensor([1 / 60]),
            "fnum": 2.8,
        }
        _, gt = camera.render(data, render_mode="psf_patch", output_type="rggbif")
        raw_expected = 0.18 * 100 * 0.9 / (4 * 2.8**2) / 60 * 100 / 78  # 0.01104 -> ~2206 DN
        assert gt[:, [1, 2]].mean().item() == pytest.approx(raw_expected, abs=1.5 / 14335)

    def test_program_auto_exposure(self, camera):
        """Program AE: dim scenes hold t at 1/30 s and raise ISO; bright scenes shorten t at ISO 100."""
        data = {
            "img": torch.rand(1, 3, 64, 64).repeat(2, 1, 1, 1),
            "field_center": torch.zeros(2, 2),
            "lux": torch.tensor([10.0, 1000.0]),
        }
        _, gt = camera.render(data, render_mode="psf_patch", output_type="rggbif")
        t, iso = data["exposure_time"], data["iso"]
        assert t[0].item() == pytest.approx(1 / 30) and iso[0].item() > 1000
        assert t[1].item() < 1 / 30 and iso[1].item() == 100
        assert data["wb_gains"].shape == (2, 3)
        green = gt[:, [1, 2]].mean(dim=(1, 2, 3))
        assert torch.allclose(green, torch.full_like(green, camera.ae.target), rtol=0.03)

    def test_lux_sets_brightness_not_content(self, camera):
        """A darker photo of the same scene gets the same settings and brightness at the same lux."""
        img = torch.rand(1, 3, 64, 64)
        data = {
            "img": torch.cat([img, img * 0.3]),
            "field_center": torch.zeros(2, 2),
            "lux": torch.tensor([100.0, 100.0]),
        }
        _, gt = camera.render(data, render_mode="psf_patch", output_type="rggbif")
        assert data["exposure_time"][0].item() == pytest.approx(data["exposure_time"][1].item())
        assert data["iso"][0].item() == pytest.approx(data["iso"][1].item())
        green = gt[:, [1, 2]].mean(dim=(1, 2, 3))
        assert green[0].item() == pytest.approx(green[1].item(), rel=1e-3)

    def test_shutter_priority(self, camera):
        """Without iso, AE picks ISO from lux and writes it back for noise and packing."""
        img = torch.rand(1, 3, 64, 64).repeat(2, 1, 1, 1)
        data = {
            "img": img,
            "exposure_time": torch.tensor([1 / 60, 1 / 60]),
            "field_center": torch.zeros(2, 2),
            "lux": torch.tensor([10.0, 100.0]),
        }
        lq, gt = camera.render(data, render_mode="psf_patch", output_type="rggbif")
        iso = data["iso"]
        assert iso[0].item() == pytest.approx(10 * iso[1].item(), rel=1e-3)
        assert torch.allclose(lq[:, 4, 0, 0], iso / 1000)
        green = gt[:, [1, 2]].mean(dim=(1, 2, 3))
        assert torch.allclose(green, torch.full_like(green, camera.ae.target), rtol=0.03)

    def test_iso_encoding_log2(self, camera):
        """log2 ISO channel: 0 at ISO 100, 1 at ISO 25600."""
        data = {
            "img": torch.rand(2, 3, 64, 64),
            "iso": torch.tensor([100.0, 25600.0]),
            "field_center": torch.zeros(2, 2),
        }
        try:
            camera.iso_encoding = "log2"
            lq, _ = camera.render(data, render_mode="psf_patch", output_type="rggbif")
        finally:
            camera.iso_encoding = "linear"
        assert lq[:, 4, 0, 0].tolist() == pytest.approx([0.0, 1.0])


class TestRelativeIllumination:
    """Test the relative illumination slot in Camera."""

    def test_off_by_default(self, camera):
        img = torch.rand(1, 3, 16, 16)
        assert camera.ri_map is None
        assert camera.apply_relative_illumination(img) is img

    def test_patch_orientation(self, camera):
        """Patch centers sample the full-sensor map: x right, y up, row 0 at the top."""
        img = torch.ones(2, 3, 64, 64)
        try:
            camera.ri_map = torch.linspace(0, 1, 33).repeat(17, 1)  # bright on the right
            out = camera.apply_relative_illumination(img, torch.tensor([[0.5, 0.0], [-0.5, 0.0]]))
            assert out.mean(dim=(1, 2, 3)).tolist() == pytest.approx([0.75, 0.25], abs=1e-3)

            camera.ri_map = torch.linspace(1, 0, 17).view(17, 1).repeat(1, 33)  # bright on top
            out = camera.apply_relative_illumination(img, torch.tensor([[0.0, 0.5], [0.0, -0.5]]))
            assert out.mean(dim=(1, 2, 3)).tolist() == pytest.approx([0.75, 0.25], abs=1e-3)
        finally:
            camera.ri_map = None

    def test_render_applies_to_degraded_only(self, camera):
        """RI darkens the degraded image and leaves the ground truth unchanged."""
        data = {
            "img": torch.rand(1, 3, 64, 64),
            "iso": torch.tensor([100.0]),
            "field_center": torch.tensor([[0.3, -0.2]]),
        }
        # Noise off, so the degraded image scales exactly with RI
        sensor = camera.sensor
        noise = (sensor.full_well, sensor.read_noise_pre_gain, sensor.read_noise_post_gain)
        try:
            sensor.full_well, sensor.read_noise_pre_gain, sensor.read_noise_post_gain = None, 0.0, 0.0
            torch.manual_seed(0)  # PSF rays are randomly sampled
            lq0, gt0 = camera.render(dict(data), render_mode="psf_patch", output_type="rggbif")
            camera.ri_map = torch.full((8, 8), 0.5)
            torch.manual_seed(0)
            lq1, gt1 = camera.render(dict(data), render_mode="psf_patch", output_type="rggbif")
        finally:
            camera.ri_map = None
            sensor.full_well, sensor.read_noise_pre_gain, sensor.read_noise_post_gain = noise
        assert torch.equal(gt0, gt1)
        assert torch.allclose(lq1[:, :4], 0.5 * lq0[:, :4], atol=1.0 / 14335)

    def test_auto_exposure_meters_unshaded(self, camera):
        """AE ignores RI: GT stays at ae_target and the degraded image is darker by RI."""
        data = {
            "img": torch.rand(1, 3, 64, 64),
            "exposure_time": torch.tensor([1 / 60]),
            "field_center": torch.tensor([[0.9, 0.9]]),
            "lux": torch.tensor([100.0]),
        }
        try:
            camera.ri_map = torch.full((8, 8), 0.4)
            lq, gt = camera.render(data, render_mode="psf_patch", output_type="rggbif")
        finally:
            camera.ri_map = None
        assert gt[:, [1, 2]].mean().item() == pytest.approx(camera.ae.target, rel=0.03)
        assert (lq[:, :4].mean() / gt.mean()).item() == pytest.approx(0.4, rel=0.03)


class TestFieldChannel:
    """Test the rggbif field channel: radial image height over the sensor half-diagonal."""

    def field(self, camera, field_center, size=64):
        bayer = torch.full((len(field_center), 1, size, size), 2048.0)
        data = {"iso": torch.full((len(field_center),), 100.0), "field_center": torch.tensor(field_center)}
        lq, _ = camera.pack_output(bayer, bayer, data, output_type="rggbif")
        return lq[:, 5]

    def test_patch_center(self, camera):
        """Patch centers map through the physical sensor (36 x 24 mm): x and y scale differently."""
        field = self.field(camera, [[0.5, 0.0], [0.0, 0.5], [1.0, 1.0], [0.0, 0.0]])
        center = field[:, 15:17, 15:17].mean(dim=(1, 2))
        r_max = math.hypot(18.0, 12.0)
        expected = [9.0 / r_max, 6.0 / r_max, 1.0, 0.0]
        assert center.tolist() == pytest.approx(expected, abs=2e-3)

    def test_pixel_stride(self, camera):
        """Across a patch on the x axis, the field grows by 2 sensor pixels per RGGB pixel."""
        row = self.field(camera, [[0.5, 0.0]])[0, 15]
        expected = 31 * 2 * camera.sensor.pixel_size / math.hypot(18.0, 12.0)
        assert (row[-1] - row[0]).item() == pytest.approx(expected, rel=1e-3)


class TestCameraISP:
    """Camera owns the ISP; sensors only capture raw data."""

    def test_isp_paired_with_sensor(self):
        """Each sensor type gets its matching ISP, and the sensor holds none."""
        from src.camera import Camera
        from src.isp import GammaISP, InvertibleISP, MonoISP

        for sensor_type, isp_cls in (("rgb", InvertibleISP), ("mono", MonoISP), ("simple", GammaISP)):
            cam = Camera(lens_file=LENS, sensor_file=CANON_R6, sensor_type=sensor_type, device="cpu")
            assert isinstance(cam.isp, isp_cls)
            assert not hasattr(cam.sensor, "isp")

    def test_isp_from_sensor_config(self, camera):
        """The ISP takes the raw format from the sensor and its calibration from the "isp" section."""
        with open(CANON_R6) as f:
            config = json.load(f)
        isp, fmt = camera.isp, camera.sensor.raw_format
        assert (isp.black_level, isp.white_level, isp.demosaic.bayer_pattern) == (
            fmt.black_level,
            fmt.white_level,
            fmt.bayer_pattern,
        )
        assert "white_balance_d50" not in config  # calibration lives in its own section
        assert torch.allclose(isp.wb.white_balance, torch.tensor(config["isp"]["white_balance_d50"]))
        assert torch.allclose(isp.ccm.ccm_matrix[:3], torch.tensor(config["isp"]["color_matrix_d50"]))

    def test_legacy_calibration_keys(self, tmp_path):
        """Configs with the calibration at the top level still load."""
        from src.isp import load_isp_calibration

        with open(CANON_R6) as f:
            config = json.load(f)
        legacy = {k: v for k, v in config.items() if k != "isp"}
        legacy.update(config["isp"], gamma_param=2.4)
        path = tmp_path / "legacy.json"
        path.write_text(json.dumps(legacy))
        assert load_isp_calibration(str(path)) == {**config["isp"], "gamma_param": 2.4}
        assert load_isp_calibration(CANON_R6) == config["isp"]

    def test_sensor_and_isp_passed_in(self):
        """Camera takes a sensor and an ISP built elsewhere; neither needs the sensor config."""
        from src.camera import Camera
        from src.isp import MonoISP

        sensor = MonoSensor(bit=12, black_level=256, size=(36.0, 24.0), res=(3000, 2000))
        isp = MonoISP.from_raw_format(sensor.raw_format, {"gamma_param": 2.0})
        cam = Camera(lens_file=LENS, sensor=sensor, isp=isp, device="cpu")
        assert cam.sensor is sensor and cam.isp is isp
        assert (isp.blc.black_level, isp.blc.white_level) == (256, 4095)
        assert cam.unprocess.gamma.gamma_param.item() == 2.0
        assert tuple(cam.lens.sensor_size) == (36.0, 24.0)

        default = Camera(lens_file=LENS, sensor=sensor, device="cpu")
        assert isinstance(default.isp, MonoISP) and default.isp.blc.white_level == 4095

    def test_camera_needs_a_sensor(self):
        from src.camera import Camera

        with pytest.raises(ValueError, match="sensor_file or sensor"):
            Camera(lens_file=LENS, device="cpu")
        with pytest.raises(NotImplementedError, match="event"):
            Camera(lens_file=LENS, sensor_file=CANON_R6, sensor_type="event", device="cpu")

    def test_isp_from_raw_format_checks(self):
        from src.isp import GammaISP, InvertibleISP

        with pytest.raises(ValueError, match="Bayer"):
            InvertibleISP.from_raw_format(MonoSensor().raw_format)
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            GammaISP.from_raw_format(RGBSensor().raw_format)

    def test_isp_augmentation_leaves_scenes(self, camera):
        """Augmenting camera.isp changes neither the scene nor the reported gains."""
        img = torch.rand(1, 3, 8, 8)
        scene = camera.scene(img)
        calibrated = camera.isp.wb.white_balance.clone()
        torch.manual_seed(0)
        try:
            camera.isp.sample_augmentation()
            assert not torch.equal(camera.isp.wb.white_balance, calibrated)
            data = {}
            camera.three_a(torch.full((2, 3, 8, 8), 10.0), data)
            assert torch.equal(data["wb_gains"], calibrated.expand(2, 3))
            assert torch.equal(camera.scene(img), scene)
        finally:
            camera.isp.reset_augmentation()

    def test_unprocess_matches_isp(self, camera):
        """The scene stage inverts the ISP's calibrated color stages."""
        img = torch.rand(2, 3, 8, 8)
        assert torch.equal(camera.unprocess(img), camera.isp.unprocess(img))
        assert torch.equal(camera.unprocess.white_balance, camera.isp.wb.white_balance)

    def test_custom_unprocess(self):
        """Camera takes a custom scene stage."""
        from src.camera import Camera
        from src.isp import Unprocess

        unprocess = Unprocess(gamma_param=1.0)
        cam = Camera(lens_file=LENS, sensor_file=CANON_R6, device="cpu", unprocess=unprocess)
        img = torch.rand(1, 3, 8, 8)
        assert torch.equal(cam.scene(img), img.clip(1e-8))
        data = {}
        cam.three_a(torch.full((1, 3, 8, 8), 10.0), data)
        assert "wb_gains" not in data

    def test_raw2rgb(self, camera):
        """raw2rgb unpacks RGGB with the sensor's raw format, then runs the ISP."""
        from src.isp import rggb2bayer

        rggb = torch.rand(2, 4, 8, 8)
        rgb = camera.raw2rgb(rggb)
        fmt = camera.sensor.raw_format
        bayer = rggb2bayer(rggb, fmt.black_level, fmt.white_level)
        assert torch.equal(rgb, camera.isp(bayer))
        assert torch.equal(camera.raw2rgb(bayer, in_type="bayer"), rgb)
        with pytest.raises(ValueError):
            camera.raw2rgb(rggb, in_type="rgb")


class TestAutoFocus:
    """Camera applies the focus distance picked by AF."""

    def test_manual_focus(self):
        """Focusing closer moves the sensor plane back."""
        from src.camera import Camera

        default = Camera(lens_file=LENS, sensor_file=CANON_R6, device="cpu")
        near = Camera(lens_file=LENS, sensor_file=CANON_R6, device="cpu", af={"foc_dist": -1000.0})
        assert float(near.lens.d_sensor) > float(default.lens.d_sensor)

    def test_refocus_only_on_change(self, monkeypatch):
        """The lens is refocused only when the AF distance changes."""
        from src.camera import Camera

        cam = Camera(lens_file=LENS, sensor_file=CANON_R6, device="cpu", af={"foc_dist": -2000.0})
        calls = []
        monkeypatch.setattr(cam.lens, "refocus", lambda foc_dist: calls.append(foc_dist))
        cam.auto_focus()
        assert calls == []
        cam.af.foc_dist = -5000.0
        cam.auto_focus()
        cam.auto_focus()
        assert calls == [-5000.0]


class TestSensorGeometry:
    """Camera keeps one sensor geometry: the sensor's, copied to the lens."""

    def test_set_sensor(self):
        from src.camera import Camera

        cam = Camera(lens_file=LENS, sensor_file=CANON_R6, device="cpu")
        assert (tuple(cam.lens.sensor_size), tuple(cam.lens.sensor_res)) == (tuple(cam.sensor.size), cam.sensor.res)

        diagonal = math.hypot(*cam.sensor.size)
        cam.set_sensor(res=(64, 64))  # keeps the diagonal
        assert cam.sensor.res == cam.lens.sensor_res == (64, 64)
        assert cam.sensor.size == tuple(cam.lens.sensor_size)
        assert math.hypot(*cam.sensor.size) == pytest.approx(diagonal)
        assert cam.sensor.pixel_size == pytest.approx(cam.lens.pixel_size)

        cam.set_sensor(res=(300, 200), size=(6.0, 4.0))
        assert (cam.sensor.size, cam.sensor.res) == ((6.0, 4.0), (300, 200))
        assert cam.lens.pixel_size == pytest.approx(0.02)


class TestCameraDevice:
    """Camera puts every part on one device."""

    def test_default_device_reaches_every_part(self, monkeypatch):
        """With device=None, the sensor and ISP get the device Camera resolved, not None."""
        from src.camera import Camera
        from src.isp import InvertibleISP

        seen = {}
        for cls in (RGBSensor, InvertibleISP):
            original = cls.to

            def spy(self, device, _original=original, _name=cls.__name__):
                seen[_name] = device
                return _original(self, device)

            monkeypatch.setattr(cls, "to", spy)
        cam = Camera(lens_file=LENS, sensor_file=CANON_R6)
        assert seen == {"RGBSensor": cam.device, "InvertibleISP": cam.device}
        assert torch.device(cam.lens.device).type == torch.device(cam.device).type


class TestCameraRenderModes:
    """Each render mode gets the lens arguments it needs, and nothing else."""

    @pytest.fixture(scope="class")
    def small_camera(self):
        from src.camera import Camera

        cam = Camera(lens_file=LENS, sensor_file=CANON_R6, device="cpu")
        cam.set_sensor(res=(64, 64))
        return cam

    def test_ray_tracing_ignores_depth_map(self, small_camera):
        """A depth map in data_dict (script 8 always adds one) does not reach ray tracing."""
        data = {
            "img": torch.rand(1, 3, 64, 64),
            "iso": torch.tensor([200.0]),
            "field_center": torch.zeros(1, 2),
            "depth": torch.full((1, 1, 64, 64), 3000.0),
        }
        with torch.no_grad():
            lq, _ = small_camera.render(data, render_mode="ray_tracing", output_type="rggbif")
        assert lq.shape == (1, 6, 32, 32)

    def test_unsupported_mode(self, small_camera):
        """psf_pixel is not a render mode: render raises instead of calling the lens."""
        data = {"img": torch.rand(1, 3, 64, 64), "iso": torch.tensor([200.0]), "field_center": torch.zeros(1, 2)}
        with pytest.raises(NotImplementedError, match="psf_pixel"):
            small_camera.render(data, render_mode="psf_pixel")


class TestNonBayerSensors:
    """Mono and simple sensors support RGB output; RGGB packing needs a Bayer sensor."""

    @pytest.mark.parametrize("sensor_type", ["mono", "simple"])
    def test_packed_output_needs_bayer(self, sensor_type):
        from src.camera import Camera

        cam = Camera(lens_file=LENS, sensor_file=CANON_R6, sensor_type=sensor_type, device="cpu")
        data = {"img": torch.rand(1, 3, 64, 64), "iso": torch.tensor([200.0]), "field_center": torch.zeros(1, 2)}
        with torch.no_grad():
            lq, gt = cam.render(dict(data), output_type="rgb")
        assert lq.shape[-2:] == (64, 64)
        with pytest.raises(ValueError, match="Bayer sensor"):
            cam.render(dict(data))  # default output_type="rggbif"
        with pytest.raises(ValueError, match="Bayer sensor"):
            cam.raw2rgb(torch.rand(1, 4, 8, 8))


class TestSpectralResponse:
    """Spectral input is weighted by the sensor response; camera RGB passes through."""

    WAVELENGTHS = list(range(400, 710, 10))

    def test_mono_sensor_accepts_rgb_and_spectral(self, device_auto):
        n = len(self.WAVELENGTHS)
        response = torch.linspace(0.0, 1.0, n)
        sensor = MonoSensor(wavelengths=self.WAVELENGTHS, spectral_response=response.tolist())
        sensor.to(device_auto)
        rgb = torch.rand(1, 3, 8, 8, device=device_auto)
        assert torch.allclose(sensor.response_curve(rgb), rgb.mean(dim=1, keepdim=True))
        spectral = torch.rand(1, n, 8, 8, device=device_auto)
        expected = (spectral * (response / response.sum()).to(device_auto).view(1, -1, 1, 1)).sum(dim=1, keepdim=True)
        assert torch.allclose(sensor.response_curve(spectral), expected)

    def test_rgb_sensor_projects_spectral_input(self, device_auto):
        sensor = RGBSensor.from_config(CANON_R6).to(device_auto)
        rgb = torch.rand(1, 3, 8, 8, device=device_auto)
        no_spectral = RGBSensor.from_config(CANON_R6).to(device_auto)
        no_spectral.wavelengths = None
        assert torch.equal(sensor.color_filter(rgb), no_spectral.color_filter(rgb))
        spectral = torch.rand(1, len(sensor.wavelengths), 8, 8, device=device_auto)
        projected = sensor.response_curve(spectral)
        assert projected.shape == (1, 3, 8, 8)
        assert torch.equal(sensor.color_filter(spectral), no_spectral.color_filter(projected))
