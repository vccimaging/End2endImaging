"""
Tests for src/sensor/ - Sensor classes, 3A controllers, and Camera capture.
"""

import json
import math
import os

import pytest
import torch

from src.sensor.sensor import RawFormat, Sensor
from src.sensor.mono_sensor import MonoSensor
from src.sensor.rgb_sensor import RGBSensor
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


class TestSensorSimuNoise:
    """Test base sensor noise simulation (identity)."""

    def test_simu_noise_identity(self, device_auto):
        """Default simu_noise should return input unchanged."""
        sensor = Sensor()

        img = torch.rand(1, 3, 64, 64, device=device_auto)
        img_out = sensor.simu_noise(img)
        assert torch.allclose(img, img_out)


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
            read_noise_std=1.0,
            shot_noise_std_alpha=0.5,
        )
        assert sensor.bit == 12
        assert sensor.black_level == 256
        assert sensor.nbit_max == 2**12 - 1


class TestMonoSensorNoise:
    """Test MonoSensor noise simulation."""

    def test_simu_noise_shape(self, device_auto):
        """Noise simulation should preserve shape."""
        sensor = MonoSensor()
        sensor.to(device_auto)

        img = torch.rand(1, 3, 64, 64, device=device_auto) * 500 + 64
        iso = torch.tensor([100], device=device_auto)
        img_noisy = sensor.simu_noise(img, iso)
        assert img_noisy.shape == img.shape

    def test_simu_noise_adds_variance(self, device_auto):
        """Noise should add variance to image."""
        sensor = MonoSensor()
        sensor.to(device_auto)

        img = torch.ones(1, 3, 64, 64, device=device_auto) * 512
        iso = torch.tensor([400], device=device_auto)
        img_noisy = sensor.simu_noise(img, iso)
        assert img_noisy.std() > 0

    def test_simu_noise_clipped(self, device_auto):
        """Output should be clipped to valid range."""
        sensor = MonoSensor(bit=10)
        sensor.to(device_auto)

        img = torch.rand(1, 3, 64, 64, device=device_auto) * sensor.nbit_max
        iso = torch.tensor([800], device=device_auto)
        img_noisy = sensor.simu_noise(img, iso)
        assert img_noisy.min() >= 0
        assert img_noisy.max() <= sensor.nbit_max

    def test_simu_noise_quantized(self, device_auto):
        """Output should be quantized (integer values)."""
        sensor = MonoSensor()
        sensor.to(device_auto)

        img = torch.rand(1, 3, 64, 64, device=device_auto) * 500 + 64
        iso = torch.tensor([100], device=device_auto)
        img_noisy = sensor.simu_noise(img, iso)
        assert torch.allclose(img_noisy, img_noisy.round())

    def test_simu_noise_iso_effect(self, device_auto):
        """Higher ISO should mean more noise."""
        sensor = MonoSensor()
        sensor.to(device_auto)

        img = torch.ones(1, 3, 64, 64, device=device_auto) * 512

        iso_low = torch.tensor([100], device=device_auto)
        iso_high = torch.tensor([800], device=device_auto)

        noises_low = []
        noises_high = []
        for _ in range(10):
            img_low = sensor.simu_noise(img.clone(), iso_low)
            img_high = sensor.simu_noise(img.clone(), iso_high)
            noises_low.append((img_low - img).std().item())
            noises_high.append((img_high - img).std().item())

        avg_noise_low = sum(noises_low) / len(noises_low)
        avg_noise_high = sum(noises_high) / len(noises_high)
        assert avg_noise_high > avg_noise_low


class TestMonoSensorBatch:
    """Test MonoSensor with batched input."""

    def test_batch_noise(self, device_auto):
        """Should handle batched images."""
        sensor = MonoSensor()
        sensor.to(device_auto)

        batch_size = 4
        img = torch.rand(batch_size, 3, 64, 64, device=device_auto) * 500 + 64
        iso = torch.tensor([100] * batch_size, device=device_auto)
        img_noisy = sensor.simu_noise(img, iso)
        assert img_noisy.shape == img.shape

    def test_batch_different_iso(self, device_auto):
        """Should handle different ISO per batch."""
        sensor = MonoSensor()
        sensor.to(device_auto)

        img = torch.ones(2, 3, 64, 64, device=device_auto) * 512
        iso = torch.tensor([100, 400], device=device_auto)
        img_noisy = sensor.simu_noise(img, iso)
        assert img_noisy.shape == img.shape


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


class TestMonoSensorGPU:
    """Test MonoSensor operations on GPU."""

    def test_noise_gpu(self, device_auto):
        """Noise simulation should work on GPU."""
        sensor = MonoSensor()
        sensor.to(device_auto)

        img = torch.rand(1, 3, 128, 128, device=device_auto) * 500 + 64
        iso = torch.tensor([200], device=device_auto)
        img_noisy = sensor.simu_noise(img, iso)
        assert img_noisy.device.type == device_auto.type

    def test_simu_noise_gpu(self, device_auto):
        """Noise simulation should produce correct device output on GPU."""
        sensor = MonoSensor()
        sensor.to(device_auto)

        img = torch.rand(1, 3, 128, 128, device=device_auto) * 500 + 64
        iso = torch.tensor([200], device=device_auto)
        output = sensor.simu_noise(img, iso)
        assert output.device.type == device_auto.type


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
        """Noise model accepts ISO above 800."""
        sensor = RGBSensor()
        img = torch.rand(1, 1, 16, 16, device=device_auto) * 500 + 64
        img_noisy = sensor.simu_noise(img, torch.tensor([6400.0], device=device_auto))
        assert img_noisy.shape == img.shape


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
        # canon_r6.json has no measured noise profile, so set one here
        sensor = RGBSensor(bit=14, black_level=2048, read_noise_std=2.0, shot_noise_std_alpha=0.5)
        sensor.to(device_auto)
        signal = torch.full((1, 3, 32, 32), 0.2, device=device_auto)
        clean = sensor.capture_normalized(signal, 100, noise=False)
        torch.manual_seed(0)
        low = sensor.capture_normalized(signal, 100)
        torch.manual_seed(0)
        high = sensor.capture_normalized(signal, 3200)
        assert torch.equal(low, torch.round(low))
        assert (high - clean).std() > (low - clean).std() > 0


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
        torch.manual_seed(0)  # PSF rays are randomly sampled
        lq0, gt0 = camera.render(dict(data), render_mode="psf_patch", output_type="rggbif")
        try:
            camera.ri_map = torch.full((8, 8), 0.5)
            torch.manual_seed(0)
            lq1, gt1 = camera.render(dict(data), render_mode="psf_patch", output_type="rggbif")
        finally:
            camera.ri_map = None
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
        """The RGB ISP reads its calibration from the sensor config file."""
        with open(CANON_R6) as f:
            config = json.load(f)
        isp = camera.isp
        assert (isp.bit, isp.black_level) == (config["bit"], config["black_level"])
        assert isp.demosaic.bayer_pattern == camera.sensor.bayer_pattern
        assert torch.allclose(isp.wb.white_balance, torch.tensor(config["white_balance_d50"]))

    def test_one_isp_for_scene_and_wb_gains(self, camera):
        """Augmenting camera.isp changes both the unprocessed scene and the reported gains."""
        img = torch.rand(1, 3, 8, 8)
        scene = camera.scene(img)
        torch.manual_seed(0)
        try:
            camera.isp.sample_augmentation()
            data = {}
            camera.three_a(torch.full((2, 3, 8, 8), 10.0), data)
            assert torch.equal(data["wb_gains"], camera.isp.wb.white_balance.expand(2, 3))
            assert not torch.allclose(camera.scene(img), scene)
        finally:
            camera.isp.reset_augmentation()
        assert torch.equal(camera.scene(img), scene)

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
        cam.lens.set_sensor_res(sensor_res=(64, 64))
        cam.sensor.res = (64, 64)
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
        assert torch.equal(sensor.linrgb2raw(rgb), no_spectral.linrgb2raw(rgb))
        spectral = torch.rand(1, len(sensor.wavelengths), 8, 8, device=device_auto)
        projected = sensor.response_curve(spectral)
        assert projected.shape == (1, 3, 8, 8)
        assert torch.equal(sensor.linrgb2raw(spectral), no_spectral.linrgb2raw(projected))
